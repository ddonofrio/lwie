use super::{Check, Setup};
use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::qwen4::Mixer;
use lwie_qwen4_metal::recurrent::{Memory, Recurrent, Step, Tape, Weights};
use lwie_qwen4_metal::reference::{RecurrentOutput, Stage};
use std::io;

/// The kernel computes in f32 with sums in another order.
const LIMIT: f64 = 1e-5;
/// A row that is kept leaves the bits of a plain step.
const EQUAL: f64 = 0.0;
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
        report.compare(format!("block {block}, trees"), EQUAL, &expected, &found);
        report.compare(format!("block {block}, state"), EQUAL, &plain.state(), &passes.state());
        Ok(())
    }
}
