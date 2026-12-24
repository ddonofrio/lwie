use super::{Check, Setup};
use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::qwen4::{self, Mixer};
use lwie_qwen4_metal::recurrent::{Memory, Recurrent, Step, Tape, Weights};
use lwie_qwen4_metal::reference::{RecurrentOutput, Stage};
use std::io;

/// The kernel computes in f32 with sums in another order.
const LIMIT: f64 = 1e-5;
/// Rows of the text in a pass, and rows beside them that are refused.
const DRAFTED: usize = 8;

struct Rows {
    kernel: Recurrent,
    /// Whether the check runs on what the products of the row before gave.
    late: bool,
}

pub fn check(setup: &Setup<'_>, late: bool) -> io::Result<Box<dyn Check>> {
    Ok(Box::new(Rows { kernel: Recurrent::new(setup.device)?, late }))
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

/// The gated rows in f64 from the same products. They tell the rounding of the kernel
/// from that of the reference, which is in f32 too.
fn exact(setup: &Setup<'_>, tensors: &qwen4::Recurrent<'_>, products: &RecurrentOutput) -> io::Result<Vec<f64>> {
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

    let rows = products.projected.len() / WIDTH;
    let mixed: Vec<f64> = (0..rows * RAW).map(|at| {
        let (row, channel) = (at / RAW, at % RAW);
        let sum: f64 = (0..4).filter(|tap| row + tap >= 3)
            .map(|tap| taps[channel * 4 + tap] * f64::from(products.projected[(row + tap - 3) * WIDTH + channel])).sum();
        sum * sigmoid(sum)
    }).collect();
    let mut output = vec![0.0; rows * HEADS * HEAD];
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
            let beta = sigmoid(gates[head].into());
            let decay = ((f64::from(gates[HEADS + head]) + bias[head]).exp().ln_1p() * a[head]).exp();
            let mut lines = [0.0; HEAD];
            for (line, state) in state.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
                let change = (inputs[2 * KEYS + head * HEAD + line] - decay * dot(state, &key)) * beta;
                state.iter_mut().zip(&key).for_each(|(state, key)| *state = *state * decay + change * key);
                lines[line] = dot(state, &query) / (HEAD as f64).sqrt();
            }
            let scale = 1.0 / (dot(&lines, &lines) / HEAD as f64 + 1e-6).sqrt();
            for line in 0..HEAD {
                let gate = sigmoid(products.projected[row * WIDTH + RAW + head * HEAD + line].into());
                output[(row * HEADS + head) * HEAD + line] = lines[line] * scale * norm[line] * gate;
            }
        }
    }
    Ok(output)
}

/// Prints the root mean square and the largest of the errors, over the root mean
/// square of the expected values.
fn describe(name: String, exact: &[f64], found: &[f32]) {
    let errors: Vec<_> = exact.iter().zip(found).map(|(exact, &found)| (exact - f64::from(found)).abs()).collect();
    let mean = |values: &mut dyn Iterator<Item = f64>| (values.sum::<f64>() / exact.len() as f64).sqrt();
    let size = mean(&mut exact.iter().map(|value| value * value));
    println!(
        "{name:<32} rms {:.1e}  largest {:.1e}",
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
        let right = exact(setup, tensors, &products)?;
        describe(format!("block {block}, kernel"), &right, &expected);
        describe(format!("block {block}, reference"), &right, &products.gated);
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
