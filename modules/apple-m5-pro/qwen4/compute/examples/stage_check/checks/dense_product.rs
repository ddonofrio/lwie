use super::{Check, Setup};
use lwie_qwen4_metal::check::{difference, Report};
use lwie_qwen4_metal::dense_product::{matrices, prepare, row_class, Choice, Kernel, Rows, Shape, MOST_ROWS};
use lwie_qwen4_metal::gguf::Tensor;
use lwie_qwen4_metal::qwen4::{Mix, Mixer, WIDTH};
use lwie_qwen4_metal::reference::Stage;
use std::collections::{BTreeMap, HashMap};
use std::io;

/// Rows of a pass. Three and eleven leave part of a kernel's rows empty.
const PASSES: [usize; 7] = [1, 2, 3, 4, 8, 11, 16];
/// The largest error when the rows stay in f32, over the root mean square of its row.
const EXACT: f64 = 1e-5;
/// The root mean square of the errors when the rows round to BF16.
const ROUNDED: f64 = 5e-3;

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    /// The choices of the module.
    Best,
    /// Each product in registers.
    Registers,
    /// The matrix units, over rows of f32.
    Matrix,
    /// Over matrices in the order of the file. This check has to fail.
    Unprepared,
}

/// The comparison nearest to its limits, or furthest past them, among the matrices
/// of one kind.
struct Worst {
    /// The errors over their limits. Above 1 the comparison fails.
    error: f64,
    /// Where the largest error is.
    place: Place,
    rounded: bool,
    expected: Vec<f32>,
    found: Vec<f32>,
}

/// One output of a product. Sizes are over the root mean square of its row.
struct Place {
    tensor: String,
    row: usize,
    output: usize,
    value: f64,
    /// The sum of the sizes of its terms, which bounds what rounding can do to it.
    terms: f64,
    /// The errors of the scalar product and of the kernel against sums in f64.
    scalar: f64,
    kernel: f64,
}

struct Products {
    kind: Kind,
    kernels: HashMap<(Choice, Shape, usize), Kernel>,
    worst: BTreeMap<(String, usize), Worst>,
}

pub fn check(setup: &Setup<'_>, kind: Kind) -> io::Result<Box<dyn Check>> {
    if kind != Kind::Unprepared {
        // SAFETY: no command uses the weights yet.
        unsafe { prepare(setup.weights, &matrices(&setup.model.trunk))? };
    }
    Ok(Box::new(Products { kind, kernels: HashMap::new(), worst: BTreeMap::new() }))
}

impl Products {
    /// Multiplies up to 16 rows by a matrix, for every size of a pass, and
    /// returns the scalar outputs.
    fn product(&mut self, setup: &Setup<'_>, tensor: &Tensor, values: &[f32]) -> io::Result<Vec<f32>> {
        let shape = Shape::of(tensor);
        let scalar = &setup.reference.multiply(tensor, values)?;
        let (stored, matrix) = (setup.device.buffer_of(values)?.whole(), setup.weights.view(tensor)?);
        // A kernel refuses the marked view, and this check has to reach the comparison.
        let copy = if self.kind == Kind::Unprepared {
            // SAFETY: no command writes the weights.
            Some(setup.device.buffer_of(&unsafe { matrix.read::<u8>(0, matrix.length()) })?.whole())
        } else {
            None
        };
        let matrix = copy.as_ref().unwrap_or(matrix);
        let held = values.len() / shape.inputs;
        for rows in PASSES.into_iter().filter(|&rows| rows <= held) {
            let class = row_class(rows);
            let choice = Choice::new(shape, class);
            let choice = match self.kind {
                Kind::Registers => choice.in_registers(),
                // A shape whose best choice needs more parts takes this one.
                Kind::Matrix => Choice { matrix: true, simds: 4, parts: 4, ..choice },
                _ => choice,
            };
            let kernel = match self.kernels.entry((choice, shape, class)) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => entry.insert(Kernel::new(setup.device, shape, choice, class, false)?),
            };
            let output = setup.device.buffer(rows * shape.outputs * 4)?.whole();
            let mut command = setup.device.command()?;
            let input = Rows { view: &stored, stride: shape.inputs };
            kernel.encode(&mut command, shape, matrix, input, Rows { view: &output, stride: shape.outputs }, None, rows);
            command.commit().wait()?;
            // SAFETY: the only command that uses the output has ended.
            let mut found = unsafe { output.read(0, rows * shape.outputs) };
            let mut expected = scalar[..rows * shape.outputs].to_vec();
            by_row(&mut expected, &mut found, shape.outputs);
            let (error, rounded) = (difference(&expected, &found), choice.matrix || choice.rounded);
            let error = if rounded {
                (error.mean / ROUNDED).max(error.largest / (10.0 * ROUNDED))
            } else {
                error.largest / EXACT
            };
            // The part of the name after the block.
            let name = tensor.name.splitn(3, '.').last().unwrap_or(&tensor.name).trim_end_matches(".weight");
            let name = if tensor.name.starts_with("blk.") { name } else { tensor.name.as_str() };
            let key = (name.to_owned(), rows);
            if self.worst.get(&key).is_none_or(|worst| error > worst.error) {
                let place = place(setup, tensor, values, scalar, &expected, &found)?;
                self.worst.insert(key, Worst { error, place, rounded, expected, found });
            }
        }
        Ok(scalar.clone())
    }

    fn mix(&mut self, setup: &Setup<'_>, mix: &Mix<'_>, streams: &[f32]) -> io::Result<()> {
        let down = self.product(setup, mix.down, last_rows(streams, 4 * WIDTH as usize))?;
        let (rank, rows) = (mix.up.dimensions[0] as usize, mix.down.dimensions[1] as usize);
        let low: Vec<_> = down.chunks_exact(rows).flat_map(|row| &row[..rank]).map(|value| silu(value / 4.0)).collect();
        self.product(setup, mix.up, &low).map(drop)
    }
}

/// The last rows of a stage, as many as a pass holds. The first tokens of a text
/// have rows of an unusual size.
fn last_rows(rows: &[f32], width: usize) -> &[f32] {
    &rows[rows.len().saturating_sub(MOST_ROWS * width)..]
}

/// Where `found` is furthest from `expected`, both divided by the size of their
/// rows, with the exact product of that output.
fn place(
    setup: &Setup<'_>, tensor: &Tensor, input: &[f32], scalar: &[f32], expected: &[f32], found: &[f32],
) -> io::Result<Place> {
    let shape = Shape::of(tensor);
    let error = |at: &usize| (f64::from(expected[*at]) - f64::from(found[*at])).abs();
    let at = (0..expected.len()).max_by(|a, b| error(a).total_cmp(&error(b))).unwrap_or(0);
    let (row, output) = (at / shape.outputs, at % shape.outputs);

    let mut bytes = vec![0; shape.bytes() / shape.outputs];
    setup.files.read(tensor, (output * bytes.len()) as u64, &mut bytes)?;
    let mut weights = vec![0.0; shape.inputs];
    shape.format.decode(&bytes, &mut weights)?;
    let products = weights.iter().zip(&input[row * shape.inputs..]).map(|(a, b)| f64::from(*a) * f64::from(*b));
    let (sum, terms) = products.fold((0.0, 0.0), |(sum, terms), one| (sum + one, terms + one.abs()));

    let size = size(&scalar[row * shape.outputs..][..shape.outputs]);
    let (value, terms) = (sum / size, terms / size);
    Ok(Place {
        tensor: tensor.name.clone(), row, output, value, terms,
        scalar: (f64::from(expected[at]) - value).abs(), kernel: (f64::from(found[at]) - value).abs(),
    })
}

/// The root mean square.
fn size(row: &[f32]) -> f64 {
    (row.iter().map(|value| f64::from(*value).powi(2)).sum::<f64>() / row.len() as f64).sqrt()
}

/// Divides each row by its own scalar size. Some tokens have rows far larger than
/// the rest, and their rounding would count against the size of all.
fn by_row(expected: &mut [f32], found: &mut [f32], width: usize) {
    for (expected, found) in expected.chunks_exact_mut(width).zip(found.chunks_exact_mut(width)) {
        let size = size(expected) as f32;
        if size > 0.0 {
            expected.iter_mut().chain(found).for_each(|value| *value /= size);
        }
    }
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

impl Check for Products {
    fn stage(&mut self, setup: &Setup<'_>, stage: Stage<'_>, report: &mut Report) -> io::Result<()> {
        let (trunk, width) = (&setup.model.trunk, WIDTH as usize);
        match stage {
            Stage::MixerMix { block, streams, .. } => self.mix(setup, &trunk.layers[block].mixer_mix, streams)?,
            Stage::ExpertMix { block, streams, .. } => self.mix(setup, &trunk.layers[block].expert_mix, streams)?,
            Stage::Mixer { block, input, .. } => {
                let input = last_rows(input, width);
                // The stage does not show what the output matrix reads. Another
                // product of the same rows stands in for it.
                let (first, others, output) = match &trunk.layers[block].mixer {
                    Mixer::Recurrent(own) => (own.qkv_gate, vec![own.beta_alpha], own.output),
                    Mixer::Attention(own) => (own.q, vec![own.k, own.v, own.indexer_q, own.indexer_k], own.output),
                };
                let values = self.product(setup, first, input)?;
                for tensor in others {
                    self.product(setup, tensor, input)?;
                }
                let (from, to) = (first.dimensions[1] as usize, output.dimensions[0] as usize);
                let joined: Vec<_> = values.chunks_exact(from).flat_map(|row| &row[from - to..]).copied().collect();
                self.product(setup, output, &joined)?;
            }
            Stage::Experts { block, input, .. } => {
                let (own, input) = (&trunk.layers[block].experts, last_rows(input, width));
                self.product(setup, own.router, input)?;
                let mut hidden = self.product(setup, own.shared_gate, input)?;
                let up = self.product(setup, own.shared_up, input)?;
                hidden.iter_mut().zip(up).for_each(|(gate, up)| *gate = silu(*gate) * up);
                self.product(setup, own.shared_down, &hidden)?;
            }
            Stage::OutputMix { streams, hidden } => {
                self.mix(setup, &trunk.output_mix, streams)?;
                self.product(setup, trunk.output, last_rows(hidden, width))?;
                println!("# Largest errors: matrix, rows, row, output, value, sum of term sizes, error of the scalar product, of the kernel");
                for ((name, rows), worst) in std::mem::take(&mut self.worst) {
                    let Place { tensor, row, output, value, terms, scalar, kernel } = worst.place;
                    println!("# {tensor}\t{rows}\t{row}\t{output}\t{value:.3}\t{terms:.1}\t{scalar:.1e}\t{kernel:.1e}");
                    let name = format!("{name} x{rows}");
                    if worst.rounded {
                        report.compare_rounded(name, ROUNDED, &worst.expected, &worst.found);
                    } else {
                        report.compare(name, EXACT, &worst.expected, &worst.found);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}
