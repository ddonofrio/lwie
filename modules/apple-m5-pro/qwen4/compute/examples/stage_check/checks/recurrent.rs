use super::{recurrent_rows, Check, Setup};
use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::metal::View;
use lwie_qwen4_metal::qwen4::Mixer;
use lwie_qwen4_metal::recurrent::{Memory, Recurrent, Step, Tape, Weights};
use lwie_qwen4_metal::reference::{RecurrentOutput, Stage};
use std::io;

/// The root mean square of the errors. No single one may pass ten times that: the
/// reference in f32 is itself more than this limit away from f64 in single values.
const LIMIT: f64 = 1e-5;
/// Rows of the text in a pass, and rows beside them that are refused.
const DRAFTED: usize = 8;

struct Rows {
    kernel: Recurrent,
    /// Whether the check runs on what the products of the row before gave.
    late: bool,
}

pub fn check(setup: &Setup<'_>, late: bool) -> io::Result<Box<dyn Check>> {
    Ok(Box::new(Rows {
        kernel: Recurrent::new(setup.device)?,
        late,
    }))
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
            let mut rows: Vec<f32> = tokens
                .iter()
                .flat_map(|&token| &values[token * width..][..width])
                .copied()
                .collect();
            // A step without rows still binds a buffer.
            rows.resize(rows.len().max(1), 0.0);
            device.buffer_of(&rows)
        };
        let projected = rows(&self.products.projected, Recurrent::PROJECTED_BYTES)?;
        let gates = rows(&self.products.beta_alpha, Recurrent::GATE_BYTES)?;
        let output = device.buffer(tokens.len().max(1) * Recurrent::OUTPUT_BYTES)?;
        let mut command = device.command()?;
        self.kernel.encode(
            &mut command,
            step,
            &self.memory,
            0,
            self.weights,
            &projected.whole(),
            &gates.whole(),
            &output.whole(),
        );
        command.commit().wait()?;
        // SAFETY: the only command that uses the output has ended.
        Ok(unsafe {
            output
                .whole()
                .read(0, tokens.len() * Recurrent::OUTPUT_BYTES / size_of::<f32>())
        })
    }

    fn state(&self) -> Vec<f32> {
        // SAFETY: `run` waits for each command.
        unsafe {
            self.memory
                .state(0)
                .read(0, Recurrent::STATE_BYTES / size_of::<f32>())
        }
    }
}

/// The tensors that the step reads itself, for the scalar rows.
fn read(weights: &Weights) -> recurrent_rows::Weights {
    let values = |view: &View| -> Vec<f32> {
        // SAFETY: no command writes the weights.
        unsafe { view.read(0, view.length() / size_of::<f32>()) }
    };
    recurrent_rows::Weights {
        taps: values(&weights.convolution),
        a: values(&weights.a),
        bias: values(&weights.bias),
        norm: values(&weights.norm),
    }
}

/// Prints how far rows are from those in f64, over their root mean square, and the
/// largest error over the bound of its value.
fn describe(name: String, exact: &recurrent_rows::Rows, found: &[f32]) {
    let errors: Vec<_> = exact
        .values
        .iter()
        .zip(found)
        .map(|(exact, &found)| (exact - f64::from(found)).abs())
        .collect();
    let mean =
        |values: &mut dyn Iterator<Item = f64>| (values.sum::<f64>() / errors.len() as f64).sqrt();
    let size = mean(&mut exact.values.iter().map(|value| value * value));
    let share = errors
        .iter()
        .zip(&exact.bounds)
        .map(|(error, bound)| error / bound)
        .fold(0.0, f64::max);
    println!(
        "{name:<32} rms {:.1e}  largest {:.1e}  of its bound {share:.1e}",
        mean(&mut errors.iter().map(|error| error * error)) / size,
        errors.iter().copied().fold(0.0, f64::max) / size,
    );
}

impl Check for Rows {
    fn stage(
        &mut self,
        setup: &Setup<'_>,
        stage: Stage<'_>,
        report: &mut Report,
    ) -> io::Result<()> {
        let Stage::Mixer { block, input, .. } = stage else {
            return Ok(());
        };
        let Mixer::Recurrent(tensors) = &setup.model.trunk.layers[block].mixer else {
            return Ok(());
        };
        let products = setup
            .reference
            .recurrent(block, input)?
            .expect("the block is recurrent");
        let weights = Weights::new(setup.weights, tensors)?;
        let start = || {
            io::Result::Ok(Sequence {
                setup,
                kernel: &self.kernel,
                weights: &weights,
                products: &products,
                memory: Memory::new(setup.device, 1)?,
            })
        };
        let tokens = products.gated.len() * size_of::<f32>() / Recurrent::OUTPUT_BYTES;

        let plain = start()?;
        let (mut tape, mut expected) = (Tape::new(0), Vec::new());
        for token in 0..tokens {
            let read = if self.late {
                token.saturating_sub(1)
            } else {
                token
            };
            expected.extend(plain.run(&tape.pass(&[None]), &[read])?);
            tape.keep(&[0]);
        }
        report.compare_rounded(
            format!("block {block}, one row"),
            LIMIT,
            &products.gated,
            &expected,
        );
        let own = read(&weights);
        let exact = recurrent_rows::exact(&own, &products.projected, &products.beta_alpha);
        let (values, bounds): (Vec<_>, Vec<_>) = exact
            .values
            .iter()
            .zip(&exact.bounds)
            .map(|(&value, &bound)| (value as f32, bound as f32))
            .unzip();
        report.compare_bounded(
            format!("block {block}, f64 rows"),
            LIMIT,
            &values,
            &expected,
            &bounds,
        );
        let scalar = recurrent_rows::rounded(&own, &products.projected, &products.beta_alpha);
        for (name, found) in [
            ("kernel", &expected),
            ("kernel in scalar f32", &scalar),
            ("reference", &products.gated),
        ] {
            describe(format!("block {block}, {name}"), &exact, found);
        }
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
                parents.push(if row % 2 == 0 {
                    row.checked_sub(1)
                } else {
                    Some(drafted + row - 1)
                });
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
        report.compare_rounded(format!("block {block}, trees"), LIMIT, &expected, &found);
        report.equal_bits(
            format!("block {block}, state"),
            &plain.state(),
            &passes.state(),
        );
        Ok(())
    }
}
