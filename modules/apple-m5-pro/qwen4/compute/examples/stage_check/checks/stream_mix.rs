use super::dense_product::{exact, TERM};
use super::{Check, Setup};
use lwie_qwen4_metal::check::{difference, largest_share, Report};
use lwie_qwen4_metal::dense_product::{
    matrices, prepare, row_class, Choice, DenseProducts, Rows, Shape, MOST_ROWS,
};
use lwie_qwen4_metal::gguf::Tensor;
use lwie_qwen4_metal::qwen4::{Mix, Mixer, MIX_RANK, STREAMS, STREAM_WIDTH, WIDTH};
use lwie_qwen4_metal::reference::{Mixed, Stage};
use lwie_qwen4_metal::stream_mix::{Half, MixWeights, Norm, Scratch, StreamMixes};
use std::collections::BTreeMap;
use std::io;

/// Rows of a pass. Three and eleven leave part of a kernel's rows empty.
const PASSES: [usize; 7] = [1, 2, 3, 4, 8, 11, 16];
/// The error when the rows stay in f32, over the root mean square of its row, or for
/// the mixed row over the terms of the value where those are larger. A few streams
/// have values 50 times the size of the mixed row, which small gates cancel.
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
    /// The choices of the module, with the scales computed by every group.
    Each,
    /// The choices of the module, with the scales and the add in a dispatch before.
    Given,
    /// The choices of the module, with normed streams from a dispatch before, which adds too.
    Before,
    /// Kernels that expect normed streams. This check has to fail.
    Unnormed,
}

/// The comparison with the largest error among the blocks.
struct Worst {
    /// The errors over their limits. Above 1 the comparison fails.
    error: f64,
    rounded: bool,
    expected: Vec<f32>,
    found: Vec<f32>,
    bounds: Vec<f32>,
}

/// A mixed value. All but `gates` is over the root mean square of its row.
struct Place {
    /// The errors of the kernel and of the scalar reference against sums in f64.
    kernel: f64,
    scalar: f64,
    value: f64,
    terms: f64,
    gates: f64,
}

struct Mixes {
    kind: Kind,
    kernels: StreamMixes,
    products: DenseProducts,
    scratch: Scratch,
    worst: BTreeMap<(&'static str, usize), Worst>,
    places: BTreeMap<(&'static str, usize), (bool, Place)>,
}

pub fn check(setup: &Setup<'_>, kind: Kind) -> io::Result<Box<dyn Check>> {
    let (device, trunk) = (setup.device, &setup.model.trunk);
    // SAFETY: no command uses the weights yet.
    unsafe { prepare(setup.weights, &matrices(trunk))? };
    let kernels = match kind {
        Kind::Best => StreamMixes::new(device)?,
        Kind::Registers => {
            StreamMixes::with(device, |half, _, _| half.in_registers(), |_| Norm::DEFAULT)?
        }
        // The choices from four rows on are in the matrix units.
        Kind::Matrix => StreamMixes::with(
            device,
            |half, norm, rows| half.choice(norm, rows.max(4)),
            |_| Norm::DEFAULT,
        )?,
        Kind::Each => StreamMixes::with(
            device,
            |half, norm, rows| half.choice(norm, rows),
            |_| Norm::Each,
        )?,
        Kind::Given => StreamMixes::with(
            device,
            |half, norm, rows| half.choice(norm, rows),
            |_| Norm::Given,
        )?,
        Kind::Before => StreamMixes::with(
            device,
            |half, norm, rows| half.choice(norm, rows),
            |_| Norm::Before,
        )?,
        Kind::Unnormed => {
            StreamMixes::with(device, |half, _, _| half.in_registers(), |_| Norm::Before)?
        }
    };
    let adding: Vec<_> = trunk
        .layers
        .iter()
        .flat_map(|layer| [mixer_output(&layer.mixer), layer.experts.shared_down])
        .flat_map(|tensor| [(Shape::of(tensor), false), (Shape::of(tensor), true)])
        .collect();
    let products = DenseProducts::new(device, &adding)?;
    Ok(Box::new(Mixes {
        kind,
        kernels,
        products,
        scratch: Scratch::new(device)?,
        worst: BTreeMap::new(),
        places: BTreeMap::new(),
    }))
}

fn mixer_output<'a>(mixer: &Mixer<'a>) -> &'a Tensor {
    match mixer {
        Mixer::Recurrent(own) => own.output,
        Mixer::Attention(own) => own.output,
    }
}

fn uses_units(norm: Norm, rows: usize) -> bool {
    [Half::Down, Half::Up]
        .iter()
        .any(|half| half.choice(norm, rows).matrix)
}

/// A mix computed in f64 from the rows of the stage.
struct Exact {
    mixed: Vec<f32>,
    weights: Vec<f32>,
    /// The mean size of the terms of each mixed value without their gates, which is
    /// how far the value moves for each unit that its gates move.
    terms: Vec<f32>,
    /// The largest sum of the sizes of the terms of a value's four gates.
    gates: Vec<f64>,
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn exact_mix(setup: &Setup<'_>, mix: &Mix<'_>, streams: &[f32], norm: &[f32]) -> io::Result<Exact> {
    let (width, wide, count, rank) = (
        WIDTH as usize,
        STREAM_WIDTH as usize,
        STREAMS as usize,
        MIX_RANK as usize,
    );
    let normed: Vec<f64> = streams
        .chunks_exact(width)
        .zip(norm.chunks_exact(width).cycle())
        .flat_map(|(stream, norm)| {
            let mean = stream
                .iter()
                .map(|value| f64::from(*value).powi(2))
                .sum::<f64>()
                / width as f64;
            let scale = (mean + 1e-6).sqrt().recip();
            stream
                .iter()
                .zip(norm)
                .map(move |(value, norm)| f64::from(*value) * scale * f64::from(*norm))
        })
        .collect();
    let single = |values: &[f64]| values.iter().map(|value| *value as f32).collect::<Vec<_>>();
    let outputs = Shape::of(mix.down).outputs;
    let (sums, _) = exact(setup, mix.down, &single(&normed))?;
    let low: Vec<f64> = sums
        .chunks_exact(outputs)
        .flat_map(|row| &row[..rank])
        .map(|sum| sum / 4.0 * sigmoid(sum / 4.0))
        .collect();
    let weights: Vec<f64> = sums
        .chunks_exact(outputs)
        .flat_map(|row| &row[rank..])
        .map(|sum| 2.0 * sigmoid(sum / 4.0))
        .collect();
    let (gates, sizes) = exact(setup, mix.up, &single(&low))?;
    let value = |of: &dyn Fn(usize) -> f64| -> Vec<f64> {
        (0..streams.len() / count)
            .map(|at| {
                (0..count)
                    .map(|stream| of(at / width * wide + stream * width + at % width))
                    .sum::<f64>()
                    / count as f64
            })
            .collect()
    };
    Ok(Exact {
        mixed: single(&value(&|at| normed[at] * sigmoid(gates[at]))),
        weights: single(&weights),
        terms: single(&value(&|at| normed[at].abs())),
        gates: (0..streams.len() / count)
            .map(|at| {
                (0..count)
                    .map(|stream| sizes[at / width * wide + stream * width + at % width])
                    .fold(0.0, f64::max)
            })
            .collect(),
    })
}

/// The root mean square.
fn size(row: &[f32]) -> f32 {
    (row.iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>()
        / row.len() as f64)
        .sqrt() as f32
}

/// The bound of every value of rows that stay in f32.
fn exact_bounds(expected: &[f32], width: usize) -> Vec<f32> {
    expected
        .chunks_exact(width)
        .flat_map(|row| vec![size(row) * EXACT as f32; width])
        .collect()
}

/// Divides each row by its own scalar size, so a row of unusual size does not hide the others.
fn by_row(width: usize, expected: &mut [f32], found: &mut [f32], bounds: &mut [f32]) {
    let rows = expected
        .chunks_exact_mut(width)
        .zip(found.chunks_exact_mut(width))
        .zip(bounds.chunks_exact_mut(width));
    for ((expected, found), bounds) in rows {
        let size = size(expected);
        if size > 0.0 {
            expected
                .iter_mut()
                .chain(found)
                .chain(bounds)
                .for_each(|value| *value /= size);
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
            Kind::Best => uses_units(Norm::DEFAULT, rows),
            Kind::Each => uses_units(Norm::Each, rows),
            Kind::Given => uses_units(Norm::Given, rows),
            Kind::Before => uses_units(Norm::Before, rows),
        }
    }

    /// Runs a mix for every size of a pass. `added` is a matrix that writes into
    /// the streams, and it runs after the mix with the weights that this gives.
    fn mix(
        &mut self,
        setup: &Setup<'_>,
        names: [&'static str; 3],
        mix: &Mix<'_>,
        streams: &[f32],
        mixed: &Mixed,
        added: Option<&Tensor>,
    ) -> io::Result<()> {
        let (width, wide, count) = (WIDTH as usize, STREAM_WIDTH as usize, STREAMS as usize);
        let (device, weights) = (setup.device, MixWeights::new(setup.weights, mix)?);
        let streams = last_rows(streams, wide);
        let own = Mixed {
            output: last_rows(&mixed.output, width).to_vec(),
            stream_weights: last_rows(&mixed.stream_weights, count).to_vec(),
        };
        let held = streams.len() / wide;
        // SAFETY: no command writes the weights.
        let exactly = exact_mix(setup, mix, streams, &unsafe {
            weights.norm.read::<f32>(0, wide)
        })?;
        // No stage shows what the output matrix reads. The mixed row stands in for it.
        let product = added
            .map(|tensor| {
                let shape = Shape::of(tensor);
                let input: Vec<_> = own
                    .output
                    .chunks_exact(width)
                    .flat_map(|row| row.iter().cycle().take(shape.inputs))
                    .copied()
                    .collect();
                let (sums, sizes) = exact(setup, tensor, &input)?;
                io::Result::Ok((
                    tensor,
                    shape,
                    device.buffer_of(&input)?.whole(),
                    sums,
                    sizes,
                ))
            })
            .transpose()?;
        for rows in PASSES.into_iter().filter(|&rows| rows <= held) {
            let stored = device.buffer_of(streams)?.whole();
            let output = device.buffer(rows * width * size_of::<f32>())?.whole();
            let mut command = device.command()?;
            if self.kind == Kind::Unnormed {
                self.kernels
                    .kernel(Half::Down, weights.down_shape, rows)
                    .encode_down(&mut command, &weights, &stored, &self.scratch, rows);
                command.barrier();
                self.kernels
                    .kernel(Half::Up, weights.up_shape, rows)
                    .encode_up(
                        &mut command,
                        &weights,
                        &stored,
                        &self.scratch,
                        Rows {
                            view: &output,
                            stride: width,
                        },
                        rows,
                    );
            } else {
                self.kernels.encode_down(
                    &mut command,
                    &weights,
                    &stored,
                    None,
                    &self.scratch,
                    rows,
                );
                command.barrier();
                self.kernels.encode_up(
                    &mut command,
                    &weights,
                    &stored,
                    &self.scratch,
                    Rows {
                        view: &output,
                        stride: width,
                    },
                    rows,
                );
            }
            // The output of a block that its product leaves to the next mix.
            let branch = self
                .kernels
                .adds(rows)
                .then(|| device.buffer(rows * width * size_of::<f32>()))
                .transpose()?
                .map(|buffer| buffer.whole());
            if let Some((tensor, shape, input, ..)) = &product {
                command.barrier();
                let input = Rows {
                    view: input,
                    stride: shape.inputs,
                };
                let matrix = setup.weights.view(tensor)?;
                if let Some(branch) = &branch {
                    self.products.encode(
                        &mut command,
                        *shape,
                        matrix,
                        input,
                        Rows {
                            view: branch,
                            stride: width,
                        },
                        rows,
                    );
                } else {
                    self.products.encode_add(
                        &mut command,
                        *shape,
                        matrix,
                        input,
                        &stored,
                        &self.scratch.weights,
                        rows,
                    );
                }
            }
            command.commit().wait()?;
            // SAFETY: the only command that uses these buffers has ended.
            let (output, used): (Vec<f32>, Vec<f32>) = unsafe {
                (
                    output.read(0, rows * width),
                    self.scratch.weights.read(0, rows * count),
                )
            };
            if let (Some(branch), Some(_)) = (&branch, &product) {
                // The same mix again stands in for the next. It replaces the stream weights.
                let mut command = device.command()?;
                self.kernels.encode_down(
                    &mut command,
                    &weights,
                    &stored,
                    Some(branch),
                    &self.scratch,
                    rows,
                );
                command.commit().wait()?;
            }
            let weights = used;
            // SAFETY: as above.
            let after: Vec<f32> = unsafe { stored.read(0, streams.len()) };
            let rounded = self.rounds(rows);
            let expected = &exactly.mixed[..rows * width];
            self.furthest(names[0], rows, rounded, &exactly, &own.output, &output);
            let bounds = if rounded {
                exactly.terms[..rows * width]
                    .iter()
                    .map(|terms| terms * GATE)
                    .collect()
            } else {
                exact_bounds(expected, width)
                    .iter()
                    .zip(&exactly.terms)
                    .map(|(bound, terms)| bound.max(terms * EXACT as f32))
                    .collect()
            };
            self.keep(names[0], rows, width, rounded, expected, output, bounds);
            if let Some((_, shape, _, sums, sizes)) = &product {
                // The add uses the weights of the kernel, so its own error stands alone.
                let used = weights.clone();
                let expected = &exactly.weights[..rows * count];
                let bounds = if rounded {
                    vec![2.0 * GATE; rows * count]
                } else {
                    exact_bounds(expected, count)
                };
                self.keep(names[1], rows, count, rounded, expected, weights, bounds);

                let choice = Choice::new(*shape, row_class(rows));
                let rounded = choice.matrix || choice.rounded;
                // The rows after the pass stay as they were.
                let (mut expected, mut bounds) = (streams.to_vec(), vec![0.0; streams.len()]);
                for (at, (value, bound)) in expected
                    .iter_mut()
                    .zip(&mut bounds)
                    .take(rows * wide)
                    .enumerate()
                {
                    let (weight, output) =
                        (f64::from(used[at / width]), at / wide * width + at % width);
                    let after = f64::from(*value) + weight * sums[output];
                    // The product and the add round to f32 too.
                    let float = (f64::from(value.abs()) + after.abs()) * f64::from(f32::EPSILON);
                    *bound = (weight * sizes[output] * TERM + float) as f32;
                    *value = after as f32;
                }
                if !rounded {
                    bounds = exact_bounds(&expected, width);
                }
                self.keep(names[2], rows, width, rounded, &expected, after, bounds);
            }
        }
        Ok(())
    }

    /// Notes the mixed value whose kernel is furthest from the sums in f64, over the
    /// size of its row, with the error of the scalar reference in f32 there.
    fn furthest(
        &mut self,
        name: &'static str,
        rows: usize,
        rounded: bool,
        exactly: &Exact,
        scalar: &[f32],
        found: &[f32],
    ) {
        let width = WIDTH as usize;
        for (row, own) in exactly.mixed.chunks_exact(width).take(rows).enumerate() {
            let size = f64::from(size(own));
            for (column, value) in own.iter().enumerate() {
                let at = row * width + column;
                let error = |other: f32| (f64::from(other) - f64::from(*value)).abs() / size;
                let place = Place {
                    kernel: error(found[at]),
                    scalar: error(scalar[at]),
                    value: f64::from(*value) / size,
                    terms: f64::from(exactly.terms[at]) / size,
                    gates: exactly.gates[at],
                };
                if self
                    .places
                    .get(&(name, rows))
                    .is_none_or(|worst| place.kernel > worst.1.kernel)
                {
                    self.places.insert((name, rows), (rounded, place));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn keep(
        &mut self,
        name: &'static str,
        rows: usize,
        width: usize,
        rounded: bool,
        expected: &[f32],
        mut found: Vec<f32>,
        mut bounds: Vec<f32>,
    ) {
        let mut expected = expected.to_vec();
        by_row(width, &mut expected, &mut found, &mut bounds);
        let limit = if rounded { ROUNDED } else { EXACT };
        let error = (difference(&expected, &found).mean / limit)
            .max(largest_share(&expected, &found, &bounds));
        if self
            .worst
            .get(&(name, rows))
            .is_none_or(|worst| error > worst.error)
        {
            self.worst.insert(
                (name, rows),
                Worst {
                    error,
                    rounded,
                    expected,
                    found,
                    bounds,
                },
            );
        }
    }
}

impl Check for Mixes {
    fn stage(
        &mut self,
        setup: &Setup<'_>,
        stage: Stage<'_>,
        report: &mut Report,
    ) -> io::Result<()> {
        let trunk = &setup.model.trunk;
        match stage {
            Stage::MixerMix {
                block,
                streams,
                mixed,
            } => {
                let layer = &trunk.layers[block];
                let names = ["mixer mix", "mixer mix, weights", "mixer mix, combine"];
                self.mix(
                    setup,
                    names,
                    &layer.mixer_mix,
                    streams,
                    mixed,
                    Some(mixer_output(&layer.mixer)),
                )
            }
            Stage::ExpertMix {
                block,
                streams,
                mixed,
            } => {
                let layer = &trunk.layers[block];
                let names = ["expert mix", "expert mix, weights", "expert mix, combine"];
                self.mix(
                    setup,
                    names,
                    &layer.expert_mix,
                    streams,
                    mixed,
                    Some(layer.experts.shared_down),
                )
            }
            Stage::OutputMix { streams, hidden } => {
                let mixed = Mixed {
                    output: hidden.to_vec(),
                    stream_weights: Vec::new(),
                };
                self.mix(
                    setup,
                    ["output mix"; 3],
                    &trunk.output_mix,
                    streams,
                    &mixed,
                    None,
                )?;
                println!("# Largest errors: mix, rows, rounded, of the kernel, of the scalar reference, value, its terms without gates, terms of its gates");
                for ((name, rows), (rounded, place)) in std::mem::take(&mut self.places) {
                    let Place {
                        kernel,
                        scalar,
                        value,
                        terms,
                        gates,
                    } = place;
                    println!("# {name}\t{rows}\t{rounded}\t{kernel:.1e}\t{scalar:.1e}\t{value:.2}\t{terms:.2}\t{gates:.2}");
                }
                for ((name, rows), worst) in std::mem::take(&mut self.worst) {
                    let shown = format!("{name} x{rows}");
                    report.compare_bounded(
                        shown,
                        if worst.rounded { ROUNDED } else { EXACT },
                        &worst.expected,
                        &worst.found,
                        &worst.bounds,
                    );
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}
