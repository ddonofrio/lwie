use super::{Check, Setup};
use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::qwen4::{self, Mixer};
use lwie_qwen4_metal::recurrent::{Memory, Recurrent, Step, Tape, Weights};
use lwie_qwen4_metal::reference::{RecurrentOutput, Stage};
use std::io;

/// The kernel computes in f32 with sums in another order.
const LIMIT: f64 = 1e-5;
/// The largest rounding error allowed to a sum, over the sum of the sizes of its
/// terms: 32 units in the last place of f32.
const ROUNDING: f64 = 32.0 / (1 << 24) as f64;
/// Rows of the text in a pass, and rows beside them that are refused.
const DRAFTED: usize = 8;

struct Rows {
    kernel: Recurrent,
    /// Whether the check runs on what the products of the row before gave.
    late: bool,
}

pub fn check(setup: &Setup<'_>, late: bool, macros: &[(&str, i64)]) -> io::Result<Box<dyn Check>> {
    Ok(Box::new(Rows { kernel: Recurrent::compile(setup.device, 8, macros)?, late }))
}

/// One sequence in one block.
struct Sequence<'a> {
    setup: &'a Setup<'a>,
    kernel: &'a Recurrent,
    weights: &'a Weights,
    products: &'a RecurrentOutput,
    memory: Memory,
}

impl Sequence<'_> {
    /// Runs a step on the products of these tokens, one for each row.
    fn run(&self, step: &Step, tokens: &[usize]) -> io::Result<Vec<f32>> {
        let device = self.setup.device;
        let rows = |values: &[f32], bytes: usize| {
            let width = bytes / size_of::<f32>();
            let mut rows: Vec<f32> = tokens.iter().flat_map(|&token| &values[token * width..][..width]).copied().collect();
            // A step without rows still binds a buffer.
            rows.resize(rows.len().max(1), 0.0);
            device.buffer_of(&rows)
        };
        let projected = rows(&self.products.projected, Recurrent::PROJECTED_BYTES)?;
        let gates = rows(&self.products.beta_alpha, Recurrent::GATE_BYTES)?;
        let output = device.buffer(tokens.len().max(1) * Recurrent::OUTPUT_BYTES)?;
        let mut command = device.command()?;
        self.kernel.encode(
            &mut command, step, &self.memory, 0, self.weights, &projected.whole(), &gates.whole(), &output.whole(),
        );
        command.commit().wait()?;
        // SAFETY: the only command that uses the output has ended.
        Ok(unsafe { output.whole().read(0, tokens.len() * Recurrent::OUTPUT_BYTES / size_of::<f32>()) })
    }

    fn state(&self) -> Vec<f32> {
        // SAFETY: `run` waits for each command.
        unsafe { self.memory.state(0).read(0, Recurrent::STATE_BYTES / size_of::<f32>()) }
    }
}

/// The gated rows in f64 from the same products, and what rounding may add to each
/// value. A head whose products with the state cancel gives small sums from large
/// terms, and its norm makes their rounding errors as large as the sums. With
/// `rounded` the inputs of the state, before their norm, are computed in f32.
fn exact(setup: &Setup<'_>, tensors: &qwen4::Recurrent<'_>, products: &RecurrentOutput, rounded: bool) -> io::Result<(Vec<f64>, Vec<f64>)> {
    const HEAD: usize = qwen4::RECURRENT_HEAD as usize;
    const HEADS: usize = qwen4::RECURRENT_RANK as usize;
    const RAW: usize = qwen4::RECURRENT_QKV as usize;
    const KEYS: usize = RAW / 4;
    const WIDTH: usize = RAW + HEAD * HEADS;
    let weights = |tensor| -> io::Result<Vec<f64>> {
        let view = setup.weights.view(tensor)?;
        // SAFETY: no command writes the weights.
        let values: Vec<f32> = unsafe { view.read(0, view.length() / size_of::<f32>()) };
        Ok(values.into_iter().map(f64::from).collect())
    };
    let (taps, a) = (weights(tensors.convolution)?, weights(tensors.a)?);
    let (bias, norm) = (weights(tensors.dt_bias)?, weights(tensors.norm)?);
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let sizes = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| (a * b).abs()).sum::<f64>();

    let rows = products.projected.len() / WIDTH;
    let mixed: Vec<f64> = (0..rows * RAW).map(|at| {
        let (row, channel) = (at / RAW, at % RAW);
        if rounded {
            let sum = (0..4).filter(|tap| row + tap >= 3).fold(0.0, |sum, tap| {
                sum + taps[channel * 4 + tap] as f32 * products.projected[(row + tap - 3) * WIDTH + channel]
            });
            return f64::from(sum * (1.0 / (1.0 + (-sum).exp())));
        }
        let sum: f64 = (0..4).filter(|tap| row + tap >= 3)
            .map(|tap| taps[channel * 4 + tap] * f64::from(products.projected[(row + tap - 3) * WIDTH + channel])).sum();
        sum * sigmoid(sum)
    }).collect();
    let mut output = vec![0.0; rows * HEADS * HEAD];
    let mut bounds = output.clone();
    for head in 0..HEADS {
        let mut state = vec![0.0; HEAD * HEAD];
        for row in 0..rows {
            let inputs = &mixed[row * RAW..][..RAW];
            let unit = |from: usize| {
                let values = &inputs[from + head * HEAD % KEYS..][..HEAD];
                let scale = 1.0 / (dot(values, values) + 1e-6).sqrt();
                values.iter().map(|value| value * scale).collect::<Vec<_>>()
            };
            let (query, key) = (unit(0), unit(KEYS));
            let gates = &products.beta_alpha[row * 2 * HEADS..][..2 * HEADS];
            let (mut beta, mut decay) = (
                sigmoid(gates[head].into()),
                ((f64::from(gates[HEADS + head]) + bias[head]).exp().ln_1p() * a[head]).exp(),
            );
            if rounded {
                let x = gates[HEADS + head] + bias[head] as f32;
                beta = (1.0 / (1.0 + (-gates[head]).exp())).into();
                decay = (((x.max(0.0) + (-x.abs()).exp().ln_1p()) * a[head] as f32).exp()).into();
            }
            let (mut lines, mut errors) = ([0.0; HEAD], [0.0; HEAD]);
            for (line, state) in state.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
                let change = (inputs[2 * KEYS + head * HEAD + line] - decay * dot(state, &key)) * beta;
                state.iter_mut().zip(&key).for_each(|(state, key)| *state = *state * decay + change * key);
                lines[line] = dot(state, &query) / (HEAD as f64).sqrt();
                errors[line] = ROUNDING * sizes(state, &query) / (HEAD as f64).sqrt();
            }
            let scale = 1.0 / (dot(&lines, &lines) / HEAD as f64 + 1e-6).sqrt();
            // The error of the whole head moves its norm.
            let moved = scale * (dot(&errors, &errors) / HEAD as f64).sqrt() + ROUNDING;
            for line in 0..HEAD {
                let gate = sigmoid(products.projected[row * WIDTH + RAW + head * HEAD + line].into());
                let factor = scale * norm[line] * gate;
                output[(row * HEADS + head) * HEAD + line] = lines[line] * factor;
                bounds[(row * HEADS + head) * HEAD + line] = (errors[line] + lines[line].abs() * moved) * factor.abs();
            }
        }
    }
    Ok((output, bounds))
}

/// The largest error over the bound of its value, and the largest and the root mean
/// square over the root mean square of the row.
fn describe(name: String, exact: &[f64], bounds: &[f64], found: &[f32]) {
    let errors: Vec<_> = exact.iter().zip(found).map(|(exact, &found)| (exact - f64::from(found)).abs()).collect();
    let mean = |values: &mut dyn Iterator<Item = f64>| (values.sum::<f64>() / exact.len() as f64).sqrt();
    let size = mean(&mut exact.iter().map(|value| value * value));
    let share = errors.iter().zip(bounds).map(|(error, bound)| error / bound).fold(0.0, f64::max);
    println!(
        "{name:<32} rms {:.1e}  largest {:.1e}  over its bound {share:.3}",
        mean(&mut errors.iter().map(|error| error * error)) / size, errors.iter().copied().fold(0.0, f64::max) / size,
    );
}

impl Check for Rows {
    fn stage(&mut self, setup: &Setup<'_>, stage: Stage<'_>, report: &mut Report) -> io::Result<()> {
        let Stage::Mixer { block, input, .. } = stage else { return Ok(()) };
        let Mixer::Recurrent(tensors) = &setup.model.trunk.layers[block].mixer else { return Ok(()) };
        let products = setup.reference.recurrent(block, input)?.expect("the block is recurrent");
        let weights = Weights::new(setup.weights, tensors)?;
        let start = || io::Result::Ok(Sequence {
            setup, kernel: &self.kernel, weights: &weights, products: &products, memory: Memory::new(setup.device, 1)?,
        });
        let tokens = products.gated.len() * size_of::<f32>() / Recurrent::OUTPUT_BYTES;

        let plain = start()?;
        let (mut tape, mut expected) = (Tape::new(0), Vec::new());
        for token in 0..tokens {
            let read = if self.late { token.saturating_sub(1) } else { token };
            expected.extend(plain.run(&tape.pass(&[None]), &[read])?);
            tape.keep(&[0]);
        }
        report.compare(format!("block {block}, one row"), LIMIT, &products.gated, &expected);
        let (right, bounds) = exact(setup, tensors, &products, false)?;
        describe(format!("block {block}, kernel"), &right, &bounds, &expected);
        describe(format!("block {block}, reference"), &right, &bounds, &products.gated);
        let (gated, _) = exact(setup, tensors, &products, true)?;
        let gated: Vec<_> = gated.iter().map(|&value| value as f32).collect();
        describe(format!("block {block}, f32 inputs"), &right, &bounds, &gated);
        if self.late {
            return Ok(());
        }
        if let Some(step) = tape.settle() {
            plain.run(&step, &[])?;
        }

        // The text in passes of up to eight of its tokens, each with a wrong row
        // beside it that another wrong row follows. A pass keeps one row more than
        // the pass before, up to all of them.
        let passes = start()?;
        let (mut tape, mut found, mut at) = (Tape::default(), Vec::new(), 0);
        for kept in (1..=DRAFTED).cycle() {
            let drafted = DRAFTED.min(tokens - at);
            if drafted == 0 {
                break;
            }
            let (mut parents, mut rows) = (Vec::new(), Vec::new());
            for row in 0..drafted {
                parents.push(row.checked_sub(1));
                rows.push(at + row);
            }
            for row in 0..drafted {
                parents.push(if row % 2 == 0 { row.checked_sub(1) } else { Some(drafted + row - 1) });
                rows.push((at + row + 1) * 7 % tokens);
            }
            let output = passes.run(&tape.pass(&parents), &rows)?;
            let kept = kept.min(drafted);
            found.extend_from_slice(&output[..kept * output.len() / rows.len()]);
            tape.keep(&(0..kept).collect::<Vec<_>>());
            at += kept;
        }
        if let Some(step) = tape.settle() {
            passes.run(&step, &[])?;
        }
        report.compare(format!("block {block}, trees"), LIMIT, &expected, &found);
        report.equal_bits(format!("block {block}, state"), &plain.state(), &passes.state());
        Ok(())
    }
}
