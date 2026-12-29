use super::{Check, Setup};
use lwie_qwen4_metal::check::{best_share, difference, largest_share, Report};
use lwie_qwen4_metal::decode::to_bf16;
use lwie_qwen4_metal::dense_product::{
    matrices, prepare, row_class, Choice, Kernel, Rows, Shape, MOST_ROWS,
};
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
/// The most that rounding a row to BF16 and a weight to FP16 changes one term.
/// The error of a sum is within this part of the sizes of its terms. It leaves out
/// the additions in f32. At most 512 follow one another, 8,192 inputs by 16, and each
/// moves a sum by 2^-24 of the sizes, so together they stay under 1% of this.
pub(super) const TERM: f64 = 1.0 / 256.0 + 1.0 / 2048.0;

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    /// The choices of the module.
    Best,
    /// The same over rows stored in BF16. Where they run in the matrix units, the same
    /// kernel over rows of f32 has to give the same bits.
    Stored,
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
    bounds: Vec<f32>,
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

/// The tokens whose scores the head has to put first.
const BEST: usize = 20;

struct Products {
    kind: Kind,
    kernels: HashMap<(Choice, Shape, usize), Kernel>,
    worst: BTreeMap<(String, usize), Worst>,
    /// The scores of the head whose first tokens differ most, for each size of a pass.
    scores: BTreeMap<usize, (f64, Vec<f32>, Vec<f32>)>,
    /// The first outputs of each matrix whose bits depend on how the rows are stored.
    moved: BTreeMap<(String, usize), (Vec<f32>, Vec<f32>)>,
    /// The products compared bit by bit.
    equal: usize,
}

pub fn check(setup: &Setup<'_>, kind: Kind) -> io::Result<Box<dyn Check>> {
    if kind != Kind::Unprepared {
        // SAFETY: no command uses the weights yet.
        unsafe { prepare(setup.weights, &matrices(&setup.model.trunk))? };
    }
    Ok(Box::new(Products {
        kind,
        kernels: HashMap::new(),
        worst: BTreeMap::new(),
        scores: BTreeMap::new(),
        moved: BTreeMap::new(),
        equal: 0,
    }))
}

impl Products {
    /// Multiplies up to 16 rows by a matrix, for every size of a pass, and
    /// returns the exact outputs. The scalar products are sums in f32, whose own
    /// error can pass the limit, so the kernels compare with sums in f64.
    fn product(
        &mut self,
        setup: &Setup<'_>,
        tensor: &Tensor,
        values: &[f32],
    ) -> io::Result<Vec<f32>> {
        let shape = Shape::of(tensor);
        let scalar = setup.reference.multiply(tensor, values)?;
        let (sums, terms) = exact(setup, tensor, values)?;
        let exact: Vec<f32> = sums.iter().map(|sum| *sum as f32).collect();
        let matrix = setup.weights.view(tensor)?;
        let halves: Vec<_> = values.iter().copied().map(to_bf16).collect();
        let stored = [
            setup.device.buffer_of(values)?.whole(),
            setup.device.buffer_of(&halves)?.whole(),
        ];
        // A kernel refuses the marked view, and this check has to reach the comparison.
        let copy = if self.kind == Kind::Unprepared {
            // SAFETY: no command writes the weights.
            Some(
                setup
                    .device
                    .buffer_of(&unsafe { matrix.read::<u8>(0, matrix.length()) })?
                    .whole(),
            )
        } else {
            None
        };
        let matrix = copy.as_ref().unwrap_or(matrix);
        let held = values.len() / shape.inputs;
        for rows in PASSES.into_iter().filter(|&rows| rows <= held) {
            let class = row_class(rows);
            let choice = Choice::new(shape, class);
            let choice = match self.kind {
                Kind::Stored => Choice::over_bf16(shape, class),
                Kind::Registers => choice.in_registers(),
                Kind::Matrix => Choice::units(4, 4),
                _ => choice,
            };
            // `short` changes no bit, and only late codes allow it without `direct`.
            let plain = Choice {
                rounded: false,
                direct: false,
                short: choice.short && choice.decode.late(),
                ..choice
            };
            let units =
                (choice.matrix && plain.valid(shape) && plain.fits(shape, class)).then_some(plain);
            // The part of the name after the block.
            let name = tensor
                .name
                .splitn(3, '.')
                .last()
                .unwrap_or(&tensor.name)
                .trim_end_matches(".weight");
            let name = if tensor.name.starts_with("blk.") {
                name
            } else {
                tensor.name.as_str()
            };
            let mut run = |choice: Choice| -> io::Result<Vec<f32>> {
                let kernel = match self.kernels.entry((choice, shape, class)) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(Kernel::new(setup.device, shape, choice, class, false)?)
                    }
                };
                let output = setup.device.buffer(rows * shape.outputs * 4)?.whole();
                let mut command = setup.device.command()?;
                let input = Rows {
                    view: &stored[usize::from(choice.rounded)],
                    stride: shape.inputs,
                };
                kernel.encode(
                    &mut command,
                    shape,
                    matrix,
                    input,
                    Rows {
                        view: &output,
                        stride: shape.outputs,
                    },
                    None,
                    rows,
                );
                command.commit().wait()?;
                // SAFETY: the only command that uses the output has ended.
                Ok(unsafe { output.read(0, rows * shape.outputs) })
            };
            let mut found = run(choice)?;
            if let (Kind::Stored, Some(units)) = (self.kind, units) {
                let exact = run(units)?;
                self.equal += 1;
                if exact
                    .iter()
                    .zip(&found)
                    .any(|(exact, stored)| exact.to_bits() != stored.to_bits())
                {
                    self.moved
                        .entry((tensor.name.clone(), rows))
                        .or_insert((exact, found.clone()));
                }
            }
            let mut expected = exact[..rows * shape.outputs].to_vec();
            let mut bounds: Vec<f32> = terms[..rows * shape.outputs]
                .iter()
                .map(|terms| (terms * TERM) as f32)
                .collect();
            by_row(&mut expected, &mut found, &mut bounds, shape.outputs);
            if tensor.name == setup.model.trunk.output.name {
                let share = best_share(shape.outputs, BEST, &expected, &found);
                if self
                    .scores
                    .get(&rows)
                    .is_none_or(|(worst, ..)| share > *worst)
                {
                    self.scores
                        .insert(rows, (share, expected.clone(), found.clone()));
                }
            }
            let (error, rounded) = (
                difference(&expected, &found),
                choice.matrix || choice.rounded,
            );
            let error = if rounded {
                (error.mean / ROUNDED).max(largest_share(&expected, &found, &bounds))
            } else {
                error.largest / EXACT
            };
            let key = (name.to_owned(), rows);
            if self.worst.get(&key).is_none_or(|worst| error > worst.error) {
                let place = place(tensor, &sums, &terms, &scalar, &expected, &found);
                self.worst.insert(
                    key,
                    Worst {
                        error,
                        place,
                        rounded,
                        expected,
                        found,
                        bounds,
                    },
                );
            }
        }
        Ok(exact)
    }

    fn mix(&mut self, setup: &Setup<'_>, mix: &Mix<'_>, streams: &[f32]) -> io::Result<()> {
        let down = self.product(setup, mix.down, last_rows(streams, 4 * WIDTH as usize))?;
        let (rank, rows) = (
            mix.up.dimensions[0] as usize,
            mix.down.dimensions[1] as usize,
        );
        let low: Vec<_> = down
            .chunks_exact(rows)
            .flat_map(|row| &row[..rank])
            .map(|value| silu(value / 4.0))
            .collect();
        self.product(setup, mix.up, &low).map(drop)
    }
}

/// The last rows of a stage, as many as a pass holds. The first tokens of a text
/// have rows of an unusual size.
fn last_rows(rows: &[f32], width: usize) -> &[f32] {
    &rows[rows.len().saturating_sub(MOST_ROWS * width)..]
}

/// The products of the rows in f64, and the sum of the sizes of the terms of each.
pub(super) fn exact(
    setup: &Setup<'_>,
    tensor: &Tensor,
    input: &[f32],
) -> io::Result<(Vec<f64>, Vec<f64>)> {
    let shape = Shape::of(tensor);
    let (rows, stored) = (input.len() / shape.inputs, shape.bytes() / shape.outputs);
    let share = shape
        .outputs
        .div_ceil(std::thread::available_parallelism().map_or(1, usize::from));
    // For each part of the outputs, the pairs of the first output, then of the next.
    let part = |first: usize| -> io::Result<Vec<(f64, f64)>> {
        let outputs = share.min(shape.outputs - first);
        let mut bytes = vec![0; outputs * stored];
        setup
            .files
            .read(tensor, (first * stored) as u64, &mut bytes)?;
        let mut weights = vec![0.0_f32; shape.inputs];
        let mut pairs = Vec::with_capacity(outputs * rows);
        for bytes in bytes.chunks_exact(stored) {
            shape.format.decode(bytes, &mut weights)?;
            pairs.extend(input.chunks_exact(shape.inputs).map(|row| {
                weights
                    .iter()
                    .zip(row)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .fold((0.0, 0.0), |(sum, terms), one| {
                        (sum + one, terms + one.abs())
                    })
            }));
        }
        Ok(pairs)
    };
    let parts = std::thread::scope(|scope| {
        let part = &part;
        let running: Vec<_> = (0..shape.outputs)
            .step_by(share)
            .map(|first| scope.spawn(move || part(first)))
            .collect();
        running
            .into_iter()
            .map(|one| one.join().expect("a product does not panic"))
            .collect::<io::Result<Vec<_>>>()
    })?;
    let (mut sums, mut terms) = (
        vec![0.0; rows * shape.outputs],
        vec![0.0; rows * shape.outputs],
    );
    for (at, (sum, sizes)) in parts.into_iter().flatten().enumerate() {
        let to = at % rows * shape.outputs + at / rows;
        (sums[to], terms[to]) = (sum, sizes);
    }
    Ok((sums, terms))
}

/// Where `found` is furthest from `expected`, both divided by the size of their rows.
fn place(
    tensor: &Tensor,
    sums: &[f64],
    terms: &[f64],
    scalar: &[f32],
    expected: &[f32],
    found: &[f32],
) -> Place {
    let width = Shape::of(tensor).outputs;
    let error = |at: &usize| (f64::from(expected[*at]) - f64::from(found[*at])).abs();
    let at = (0..expected.len())
        .max_by(|a, b| error(a).total_cmp(&error(b)))
        .unwrap_or(0);
    let (row, output) = (at / width, at % width);
    let size = (sums[row * width..][..width]
        .iter()
        .map(|sum| sum * sum)
        .sum::<f64>()
        / width as f64)
        .sqrt();
    Place {
        tensor: tensor.name.clone(),
        row,
        output,
        value: sums[at] / size,
        terms: terms[at] / size,
        scalar: (f64::from(scalar[at]) - sums[at]).abs() / size,
        kernel: error(&at),
    }
}

/// The root mean square.
fn size(row: &[f32]) -> f64 {
    (row.iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>()
        / row.len() as f64)
        .sqrt()
}

/// Divides each row by its own scalar size. Some tokens have rows far larger than
/// the rest, and their rounding would count against the size of all.
fn by_row(expected: &mut [f32], found: &mut [f32], bounds: &mut [f32], width: usize) {
    let rows = expected
        .chunks_exact_mut(width)
        .zip(found.chunks_exact_mut(width))
        .zip(bounds.chunks_exact_mut(width));
    for ((expected, found), bounds) in rows {
        let size = size(expected) as f32;
        if size > 0.0 {
            expected
                .iter_mut()
                .chain(found)
                .chain(bounds)
                .for_each(|value| *value /= size);
        }
    }
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

impl Check for Products {
    fn stage(
        &mut self,
        setup: &Setup<'_>,
        stage: Stage<'_>,
        report: &mut Report,
    ) -> io::Result<()> {
        let (trunk, width) = (&setup.model.trunk, WIDTH as usize);
        match stage {
            Stage::MixerMix { block, streams, .. } => {
                self.mix(setup, &trunk.layers[block].mixer_mix, streams)?
            }
            Stage::ExpertMix { block, streams, .. } => {
                self.mix(setup, &trunk.layers[block].expert_mix, streams)?
            }
            Stage::Mixer { block, input, .. } => {
                let input = last_rows(input, width);
                // The stage does not show what the output matrix reads. Another
                // product of the same rows stands in for it.
                let (first, others, output) = match &trunk.layers[block].mixer {
                    Mixer::Recurrent(own) => (own.qkv_gate, vec![own.beta_alpha], own.output),
                    Mixer::Attention(own) => (
                        own.q,
                        vec![own.k, own.v, own.indexer_q, own.indexer_k],
                        own.output,
                    ),
                };
                let values = self.product(setup, first, input)?;
                for tensor in others {
                    self.product(setup, tensor, input)?;
                }
                let (from, to) = (first.dimensions[1] as usize, output.dimensions[0] as usize);
                let joined: Vec<_> = values
                    .chunks_exact(from)
                    .flat_map(|row| &row[from - to..])
                    .copied()
                    .collect();
                self.product(setup, output, &joined)?;
            }
            Stage::Experts { block, input, .. } => {
                let (own, input) = (&trunk.layers[block].experts, last_rows(input, width));
                self.product(setup, own.router, input)?;
                let mut hidden = self.product(setup, own.shared_gate, input)?;
                let up = self.product(setup, own.shared_up, input)?;
                hidden
                    .iter_mut()
                    .zip(up)
                    .for_each(|(gate, up)| *gate = silu(*gate) * up);
                self.product(setup, own.shared_down, &hidden)?;
            }
            Stage::OutputMix { streams, hidden } => {
                self.mix(setup, &trunk.output_mix, streams)?;
                self.product(setup, trunk.output, last_rows(hidden, width))?;
                let scores = setup.model.trunk.output.dimensions[1] as usize;
                for (rows, (_, expected, found)) in std::mem::take(&mut self.scores) {
                    report.compare_best(
                        format!("first {BEST} tokens x{rows}"),
                        scores,
                        BEST,
                        &expected,
                        &found,
                    );
                }
                if self.kind == Kind::Stored {
                    println!(
                        "# {} products over both forms of the rows, {} with other bits",
                        self.equal,
                        self.moved.len()
                    );
                }
                for ((name, rows), (exact, stored)) in std::mem::take(&mut self.moved) {
                    report.equal_bits(format!("{name} x{rows}"), &exact, &stored);
                }
                println!("# Largest errors: matrix, rows, row, output, value, sum of term sizes, error of the scalar product, of the kernel");
                for ((name, rows), worst) in std::mem::take(&mut self.worst) {
                    let Place {
                        tensor,
                        row,
                        output,
                        value,
                        terms,
                        scalar,
                        kernel,
                    } = worst.place;
                    println!("# {tensor}\t{rows}\t{row}\t{output}\t{value:.3}\t{terms:.1}\t{scalar:.1e}\t{kernel:.1e}");
                    let name = format!("{name} x{rows}");
                    if worst.rounded {
                        report.compare_bounded(
                            name,
                            ROUNDED,
                            &worst.expected,
                            &worst.found,
                            &worst.bounds,
                        );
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
