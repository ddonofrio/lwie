use super::{Check, Setup};
use lwie_qwen4_metal::check::{difference, largest_share, Report};
use lwie_qwen4_metal::dense_product::{matrices, prepare, DenseProducts, Rows, Shape, MOST_ROWS};
use lwie_qwen4_metal::gguf::Tensor;
use lwie_qwen4_metal::qwen4::{Mix, Mixer, STREAMS, STREAM_WIDTH, WIDTH};
use lwie_qwen4_metal::reference::{Mixed, Stage};
use lwie_qwen4_metal::stream_mix::{Half, MixWeights, Norm, Scratch, StreamMixes};
use std::collections::BTreeMap;
use std::io;

/// Rows of a pass. Three and eleven leave part of a kernel's rows empty.
const PASSES: [usize; 7] = [1, 2, 3, 4, 8, 11, 16];
/// The largest error when the rows stay in f32, over the root mean square of its row.
const EXACT: f64 = 1e-5;
/// The root mean square of the errors when the rows round to BF16.
const ROUNDED: f64 = 5e-3;
/// What a gate or a stream weight, both sigmoids, may move when its product rounds.
/// The sum of a product can cancel, so its error has no bound near its size. A value
/// from a wrong place moves by more.
const GATE: f32 = 1.0 / 16.0;

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    /// The choices of the module.
    Best,
    /// Every product in registers.
    Registers,
    /// Every product in the matrix units.
    Matrix,
    /// The choices of the module, with the scales computed once.
    Once,
    /// Kernels that expect normed streams. This check has to fail.
    Unnormed,
}

/// The comparison with the largest error among the blocks.
struct Worst {
    /// The errors over their limits. Above 1 the comparison fails.
    error: f64,
    expected: Vec<f32>,
    found: Vec<f32>,
    bounds: Vec<f32>,
}

struct Mixes {
    kind: Kind,
    kernels: StreamMixes,
    products: DenseProducts,
    scratch: Scratch,
    worst: BTreeMap<(&'static str, usize), Worst>,
}

pub fn check(setup: &Setup<'_>, kind: Kind) -> io::Result<Box<dyn Check>> {
    let (device, trunk) = (setup.device, &setup.model.trunk);
    // SAFETY: no command uses the weights yet.
    unsafe { prepare(setup.weights, &matrices(trunk))? };
    let kernels = match kind {
        Kind::Best => StreamMixes::new(device)?,
        Kind::Registers => StreamMixes::with(device, |half, _, _| half.in_registers(), Norm::of)?,
        // The choices from four rows on are in the matrix units.
        Kind::Matrix => StreamMixes::with(device, |half, norm, rows| half.choice(norm, rows.max(4)), Norm::of)?,
        Kind::Once => StreamMixes::with(device, |half, norm, rows| half.choice(norm, rows), |_| Norm::Once)?,
        Kind::Unnormed => StreamMixes::with(device, |half, _, _| half.in_registers(), |_| Norm::Before)?,
    };
    let adding: Vec<_> = trunk.layers.iter()
        .flat_map(|layer| [mixer_output(&layer.mixer), layer.experts.shared_down])
        .map(|tensor| (Shape::of(tensor), true))
        .collect();
    let products = DenseProducts::new(device, &adding)?;
    Ok(Box::new(Mixes { kind, kernels, products, scratch: Scratch::new(device)?, worst: BTreeMap::new() }))
}

fn mixer_output<'a>(mixer: &Mixer<'a>) -> &'a Tensor {
    match mixer {
        Mixer::Recurrent(own) => own.output,
        Mixer::Attention(own) => own.output,
    }
}

fn uses_units(norm: Norm, rows: usize) -> bool {
    [Half::Down, Half::Up].iter().any(|half| half.choice(norm, rows).matrix)
}

/// The size of the terms whose mean is each value of the mixed rows, without their gates.
fn terms(streams: &[f32], norm: &[f32]) -> Vec<f32> {
    let (width, count) = (WIDTH as usize, STREAMS as usize);
    let normed: Vec<f32> = streams.chunks_exact(width).zip(norm.chunks_exact(width).cycle()).flat_map(|(stream, norm)| {
        let size = size(stream).max(1e-3);
        stream.iter().zip(norm).map(move |(value, norm)| (value * norm / size).abs())
    }).collect();
    normed.chunks_exact(width * count)
        .flat_map(|row| (0..width).map(|column| (0..count).map(|stream| row[stream * width + column]).sum::<f32>() / count as f32))
        .collect()
}

/// The root mean square.
fn size(row: &[f32]) -> f32 {
    (row.iter().map(|value| f64::from(*value).powi(2)).sum::<f64>() / row.len() as f64).sqrt() as f32
}

/// Divides each row by its own scalar size, so a row of unusual size does not hide the others.
fn by_row(width: usize, expected: &mut [f32], found: &mut [f32], bounds: &mut [f32]) {
    let rows = expected.chunks_exact_mut(width).zip(found.chunks_exact_mut(width)).zip(bounds.chunks_exact_mut(width));
    for ((expected, found), bounds) in rows {
        let size = size(expected);
        if size > 0.0 {
            expected.iter_mut().chain(found).chain(bounds).for_each(|value| *value /= size);
        }
    }
}

/// The last rows of a stage. The first tokens of a text have rows of an unusual size.
fn last_rows(rows: &[f32], width: usize) -> &[f32] {
    &rows[rows.len().saturating_sub(MOST_ROWS * width)..]
}

impl Mixes {
    /// Whether the kernels of a pass of `rows` round.
    fn rounds(&self, rows: usize) -> bool {
        match self.kind {
            Kind::Registers | Kind::Unnormed => false,
            Kind::Matrix => true,
            Kind::Best => uses_units(Norm::of(rows), rows),
            Kind::Once => uses_units(Norm::Once, rows),
        }
    }

    /// Runs a mix for every size of a pass. `added` is a matrix that writes into
    /// the streams, and it runs after the mix with the weights that this gives.
    fn mix(&mut self, setup: &Setup<'_>, names: [&'static str; 3], mix: &Mix<'_>, streams: &[f32], mixed: &Mixed, added: Option<&Tensor>) -> io::Result<()> {
        let (width, wide, count) = (WIDTH as usize, STREAM_WIDTH as usize, STREAMS as usize);
        let (device, weights) = (setup.device, MixWeights::new(setup.weights, mix)?);
        let streams = last_rows(streams, wide);
        let own = Mixed { output: last_rows(&mixed.output, width).to_vec(), stream_weights: last_rows(&mixed.stream_weights, count).to_vec() };
        let held = streams.len() / wide;
        // SAFETY: no command writes the weights.
        let bounds: Vec<_> = terms(streams, &unsafe { weights.norm.read::<f32>(0, wide) }).iter().map(|terms| terms * GATE).collect();
        // No stage shows what the output matrix reads. The mixed row stands in for it.
        let product = added.map(|tensor| {
            let shape = Shape::of(tensor);
            let input: Vec<_> = own.output.chunks_exact(width).flat_map(|row| row.iter().cycle().take(shape.inputs)).copied().collect();
            let mut after = streams.to_vec();
            setup.reference.combine(&mut after, &own, &setup.reference.multiply(tensor, &input)?);
            io::Result::Ok((tensor, shape, device.buffer_of(&input)?.whole(), after))
        }).transpose()?;
        for rows in PASSES.into_iter().filter(|&rows| rows <= held) {
            let stored = device.buffer_of(streams)?.whole();
            let output = device.buffer(rows * width * size_of::<f32>())?.whole();
            let mut command = device.command()?;
            self.kernels.encode_down(&mut command, &weights, &stored, &self.scratch, rows);
            command.barrier();
            self.kernels.encode_up(&mut command, &weights, &stored, &self.scratch, Rows { view: &output, stride: width }, rows);
            if let Some((tensor, shape, input, _)) = &product {
                command.barrier();
                let input = Rows { view: input, stride: shape.inputs };
                self.products.encode_add(&mut command, *shape, setup.weights.view(tensor)?, input, &stored, &self.scratch.weights, rows);
            }
            command.commit().wait()?;
            // SAFETY: the only command that uses these buffers has ended.
            let (output, weights, after) = unsafe { (
                output.read(0, rows * width), self.scratch.weights.read(0, rows * count), stored.read(0, streams.len()),
            ) };
            self.keep(names[0], rows, width, &own.output[..rows * width], output, bounds[..rows * width].to_vec());
            if let Some((.., expected)) = &product {
                self.keep(names[1], rows, count, &own.stream_weights[..rows * count], weights, vec![2.0 * GATE; rows * count]);
                // The rows after the pass stay as they were.
                let expected = [&expected[..rows * wide], &streams[rows * wide..]].concat();
                // A stream moves by what is added to it, so that bounds the error.
                let bounds = expected.chunks_exact(width).zip(streams.chunks_exact(width)).flat_map(|(after, before)| {
                    let added: Vec<_> = after.iter().zip(before).map(|(after, before)| after - before).collect();
                    vec![size(&added); width]
                }).collect();
                self.keep(names[2], rows, width, &expected, after, bounds);
            }
        }
        Ok(())
    }

    fn keep(&mut self, name: &'static str, rows: usize, width: usize, expected: &[f32], mut found: Vec<f32>, mut bounds: Vec<f32>) {
        let mut expected = expected.to_vec();
        by_row(width, &mut expected, &mut found, &mut bounds);
        let error = difference(&expected, &found);
        let error = if self.rounds(rows) {
            (error.mean / ROUNDED).max(largest_share(&expected, &found, &bounds))
        } else {
            error.largest / EXACT
        };
        if self.worst.get(&(name, rows)).is_none_or(|worst| error > worst.error) {
            self.worst.insert((name, rows), Worst { error, expected, found, bounds });
        }
    }
}

impl Check for Mixes {
    fn stage(&mut self, setup: &Setup<'_>, stage: Stage<'_>, report: &mut Report) -> io::Result<()> {
        let trunk = &setup.model.trunk;
        match stage {
            Stage::MixerMix { block, streams, mixed } => {
                let layer = &trunk.layers[block];
                let names = ["mixer mix", "mixer mix, weights", "mixer mix, combine"];
                self.mix(setup, names, &layer.mixer_mix, streams, mixed, Some(mixer_output(&layer.mixer)))
            }
            Stage::ExpertMix { block, streams, mixed } => {
                let layer = &trunk.layers[block];
                let names = ["expert mix", "expert mix, weights", "expert mix, combine"];
                self.mix(setup, names, &layer.expert_mix, streams, mixed, Some(layer.experts.shared_down))
            }
            Stage::OutputMix { streams, hidden } => {
                let mixed = Mixed { output: hidden.to_vec(), stream_weights: Vec::new() };
                self.mix(setup, ["output mix"; 3], &trunk.output_mix, streams, &mixed, None)?;
                for ((name, rows), worst) in std::mem::take(&mut self.worst) {
                    let shown = format!("{name} x{rows}");
                    if self.rounds(rows) {
                        report.compare_bounded(shown, ROUNDED, &worst.expected, &worst.found, &worst.bounds);
                    } else {
                        report.compare(shown, EXACT, &worst.expected, &worst.found);
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}
