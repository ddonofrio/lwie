use super::{Check, Setup};
use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::expert_step::{
    ExpertStep, Guess, Guesses, Matrices, Mechanism, Operands, Options, Output, Pass,
};
use lwie_qwen4_metal::expert_store::{ExpertFiles, Reading, Recent, Slots, ABSENT};
use lwie_qwen4_metal::gguf::Tensor;
use lwie_qwen4_metal::qwen4::{EXPERTS, WIDTH};
use lwie_qwen4_metal::reference::Stage;
use lwie_qwen4_metal::routing::USED;
use std::io;

/// Few enough that the blocks of a pass take slots from one another.
const SLOTS: usize = 1024;
/// Rows of the passes, one after another.
const PASSES: [usize; 8] = [1, 2, 3, 4, 5, 6, 8, 16];
const WEIGHTS: f64 = 1e-5;
/// Between the scores of two experts that change places.
const TIE: f32 = 1e-5;
/// The root mean square of the errors, which the rounded rows decide (issue 52).
const OUTPUT: f64 = 5e-3;
/// The most that rounding a row to BF16 and a weight to FP16 changes one term of a sum.
const TERM: f64 = 1.0 / 256.0 + 1.0 / 2048.0;

struct Steps {
    step: ExpertStep,
    store: Slots,
    matrices: Vec<Matrices>,
    turn: usize,
    differ: usize,
    guesses: Guesses,
}

pub fn check(
    setup: &Setup<'_>,
    mechanism: Mechanism,
    guesses: Guesses,
) -> io::Result<Box<dyn Check>> {
    let files = ExpertFiles::open(setup.directory, &setup.model.trunk, Reading::default())?;
    let mut store = Slots::new(setup.device, files, SLOTS, Box::new(Recent::new(SLOTS)))?;
    store.fill(&[])?;
    let layers = &setup.model.trunk.layers;
    Ok(Box::new(Steps {
        step: ExpertStep::new(
            setup.device,
            &Options {
                mechanism: Some(mechanism),
                guesses,
                ..Options::default()
            },
        )?,
        store,
        matrices: layers
            .iter()
            .enumerate()
            .map(|(block, layer)| {
                let own = Matrices::new(setup.weights, &layer.experts)?;
                layers.get(block + 1).map_or(Ok(own.clone()), |next| {
                    own.clone().with_next(setup.weights, &next.experts)
                })
            })
            .collect::<io::Result<_>>()?,
        turn: 0,
        differ: 0,
        guesses,
    }))
}

impl Steps {
    /// Prints the places of a row where the device has another expert, with both
    /// scores. An error if they do not tie.
    fn list(
        &mut self,
        setup: &Setup<'_>,
        block: usize,
        input: &[f32],
        expected: &[u32],
        found: &[u32],
    ) -> io::Result<()> {
        self.differ += 1;
        let (order, scores) = setup
            .reference
            .best_experts(block, input, EXPERTS as usize)?;
        for (place, (&left, &right)) in expected
            .iter()
            .zip(found)
            .enumerate()
            .filter(|(_, (left, right))| left != right)
        {
            let score = |expert: u32| {
                order
                    .iter()
                    .position(|&one| one == expert)
                    .map_or(f32::NAN, |at| scores[at])
            };
            let (one, other) = (score(left), score(right));
            println!("Block {block}, place {place}: expert {left} of {one} in the reference, {right} of {other} on the device");
            // False for a score that is not a number.
            let tied = (one - other).abs() <= TIE * one.abs();
            if !tied {
                return Err(io::Error::other(format!(
                    "Block {block} chooses other experts, and their scores do not tie"
                )));
            }
        }
        Ok(())
    }

    /// Compares the guesses for the rows of a pass. `table` is that of before it.
    fn compare_guesses(
        &self,
        setup: &Setup<'_>,
        block: usize,
        input: &[f32],
        table: &[u32],
        used: &[u32],
        found: &[Guess],
    ) -> io::Result<()> {
        let all = EXPERTS as usize;
        let (order, scores) = setup.reference.best_experts(block, input, all)?;
        let next = if block + 1 < self.matrices.len() {
            Some(setup.reference.best_experts(block + 1, input, all)?)
        } else {
            None
        };
        // Another expert is right if its score in the reference ties.
        let same = |order: &[u32], scores: &[f32], place: usize, expert: u32| {
            let other = order
                .iter()
                .position(|&one| one == expert)
                .map_or(f32::NAN, |at| scores[at]);
            order[place] == expert || (scores[place] - other).abs() <= TIE * scores[place].abs()
        };
        for (row, guess) in found.iter().enumerate() {
            let span = row * all..(row + 1) * all;
            let (order, scores) = (&order[span.clone()], &scores[span.clone()]);
            let place = order.iter().position(|expert| {
                table[block * all + *expert as usize] == ABSENT && !used.contains(expert)
            });
            let own = match (place, guess.same) {
                (Some(place), Some((expert, _))) => same(order, scores, place, expert),
                (None, None) => true,
                _ => false,
            };
            let following = match (&next, &guess.next) {
                (Some((order, scores)), Some(guess)) => {
                    guess.iter().enumerate().all(|(place, &(expert, _))| {
                        same(&order[span.clone()], &scores[span.clone()], place, expert)
                    })
                }
                (None, None) => true,
                _ => false,
            };
            if !own || !following {
                return Err(io::Error::other(format!(
                    "Block {block}, row {row}: another guess, {guess:?}"
                )));
            }
        }
        Ok(())
    }
}

/// A product of a row in f64 with outputs of a matrix from `first` on, and the most
/// that rounding can change each. `errors` is what the row itself may be off by.
fn product(
    setup: &Setup<'_>,
    tensor: &Tensor,
    first: usize,
    row: &[f64],
    errors: &[f64],
) -> io::Result<Vec<(f64, f64)>> {
    let outputs = tensor
        .dimensions
        .get(1)
        .map_or(1, |&outputs| outputs as usize);
    let bytes = tensor.format.row_bytes(row.len() as u64, 0..1)?.end as usize;
    let mut stored = vec![0; outputs * bytes];
    setup
        .files
        .read(tensor, (first * outputs * bytes) as u64, &mut stored)?;
    let mut weights = vec![0.0_f32; row.len()];
    stored
        .chunks_exact(bytes)
        .map(|stored| {
            tensor.format.decode(stored, &mut weights)?;
            Ok(weights.iter().zip(row).zip(errors).fold(
                (0.0, 0.0),
                |(sum, bound), ((&weight, value), error)| {
                    let weight = f64::from(weight);
                    (
                        sum + weight * value,
                        bound + weight.abs() * (error + TERM * (value.abs() + error)),
                    )
                },
            ))
        })
        .collect()
}

/// The most that rounding can change each output of the experts for one row. The
/// errors of gate and up go through their product into down.
fn bounds(
    setup: &Setup<'_>,
    block: usize,
    row: &[f32],
    chosen: &[u32],
    weights: &[f32],
) -> io::Result<Vec<f64>> {
    let tensors = &setup.model.trunk.layers[block].experts;
    let row: Vec<f64> = row.iter().copied().map(f64::from).collect();
    let exact = vec![0.0; row.len()];
    let shared = product(setup, tensors.shared_router, 0, &row, &exact)?[0].0;
    let routed = chosen.iter().zip(weights).map(|(&expert, &weight)| {
        (
            tensors.gate,
            tensors.up,
            tensors.down,
            expert as usize,
            f64::from(weight),
        )
    });
    let mut bounds = vec![0.0; row.len()];
    for (gate, up, down, expert, weight) in routed.chain([(
        tensors.shared_gate,
        tensors.shared_up,
        tensors.shared_down,
        0,
        1.0 / (1.0 + (-shared).exp()),
    )]) {
        let (gate, up) = (
            product(setup, gate, expert, &row, &exact)?,
            product(setup, up, expert, &row, &exact)?,
        );
        let (hidden, errors): (Vec<_>, Vec<_>) = gate
            .into_iter()
            .zip(up)
            .map(|((gate, off), (up, up_off))| {
                let open = gate / (1.0 + (-gate).exp());
                // The slope of SiLU stays below 1.1.
                (
                    open * up,
                    1.1 * off * (up.abs() + up_off) + open.abs() * up_off,
                )
            })
            .unzip();
        for (bound, (_, off)) in bounds
            .iter_mut()
            .zip(product(setup, down, expert, &hidden, &errors)?)
        {
            *bound += weight * off;
        }
    }
    Ok(bounds)
}

/// Rows of outputs of one block, each divided by its own size in the reference.
/// Otherwise a few tokens with far larger rows would hide the errors of the rest.
#[derive(Default)]
struct Outputs {
    expected: Vec<f32>,
    found: Vec<f32>,
    /// What rounding can do to each value whose error is over ten times the limit of
    /// the mean, which happens where the terms cancel. The others need no bound, so
    /// the share in the report is that of the values that need one.
    bounds: Vec<f32>,
}

impl Outputs {
    fn add(
        &mut self,
        expected: &[f32],
        found: &[f32],
        exact: impl FnOnce() -> io::Result<Vec<f64>>,
    ) -> io::Result<()> {
        let size = (expected
            .iter()
            .map(|value| f64::from(*value).powi(2))
            .sum::<f64>()
            / expected.len() as f64)
            .sqrt();
        let size = if size > 0.0 { size } else { 1.0 };
        let scaled = |row: &[f32]| {
            row.iter()
                .map(|value| (f64::from(*value) / size) as f32)
                .collect::<Vec<_>>()
        };
        let (expected, found, limit) = (scaled(expected), scaled(found), 10.0 * OUTPUT);
        let within = expected
            .iter()
            .zip(&found)
            .all(|(one, other)| f64::from((one - other).abs()) <= limit);
        if within {
            self.bounds.extend(expected.iter().map(|_| f32::INFINITY));
        } else {
            self.bounds
                .extend(exact()?.into_iter().zip(expected.iter().zip(&found)).map(
                    |(bound, (one, other))| {
                        if f64::from((one - other).abs()) <= limit {
                            f32::INFINITY
                        } else {
                            (bound / size) as f32
                        }
                    },
                ));
        }
        self.expected.extend(expected);
        self.found.extend(found);
        Ok(())
    }
}

impl Check for Steps {
    fn stage(
        &mut self,
        setup: &Setup<'_>,
        stage: Stage<'_>,
        report: &mut Report,
    ) -> io::Result<()> {
        if let Stage::OutputMix { .. } = stage {
            println!(
                "{} rows chose other experts of equal scores. {:?}",
                self.differ,
                self.store.counters()
            );
        }
        let Stage::Experts {
            block,
            input,
            experts,
        } = stage
        else {
            return Ok(());
        };
        let width = WIDTH as usize;
        let held = input.len() / width;
        let (mut scalar_weights, mut device_weights, mut outputs) =
            (vec![], vec![], Outputs::default());
        let mut first = 0;
        while first < held {
            let rows = PASSES[self.turn % PASSES.len()].min(held - first);
            self.turn += 1;
            let part = &input[first * width..][..rows * width];
            // The first stream then holds the output of the experts.
            let buffer =
                |values: &[f32]| setup.device.buffer_of(values).map(|buffer| buffer.whole());
            let (rows_in, stream_weights) =
                (buffer(part)?, buffer(&[1.0, 0.0, 0.0, 0.0].repeat(rows))?);
            let streams = setup.device.buffer(rows * 4 * width * 4)?.whole();
            // SAFETY: no command uses the store.
            let table = unsafe {
                self.store
                    .table()
                    .read::<u32>(0, self.matrices.len() * EXPERTS as usize)
            };
            // SAFETY: the chain ends here, and nothing else uses the store.
            let finished = unsafe {
                let mut chain = self.step.begin(
                    Pass {
                        rows,
                        session: 0,
                        token: first,
                    },
                    self.step.mechanism(),
                )?;
                let operands = Operands {
                    input: &rows_in,
                    stream_weights: &stream_weights,
                    streams: &streams,
                    output: Output::Streams,
                };
                self.step.encode(
                    &mut chain,
                    &mut self.store,
                    block,
                    &self.matrices[block],
                    operands,
                )?;
                self.step.finish(chain, &mut self.store)?
            };
            if finished.stalled {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!("Block {block} waited too long for an expert"),
                ));
            }
            // SAFETY: every command has ended.
            let ((chosen, weights), found) = unsafe {
                (
                    self.step.routes(block, rows),
                    streams.read::<f32>(0, rows * 4 * width),
                )
            };
            if self.guesses != Guesses::Off {
                // SAFETY: every command has ended.
                let guesses = unsafe {
                    self.step
                        .guesses(block, rows, block + 1 < self.matrices.len())
                };
                self.compare_guesses(setup, block, part, &table, &chosen, &guesses)?;
            }
            for row in 0..rows {
                let at = (first + row) * USED;
                let (own, scalar) = (&chosen[row * USED..][..USED], &experts.chosen[at..][..USED]);
                if own != scalar {
                    self.list(setup, block, &part[row * width..][..width], scalar, own)?;
                    continue;
                }
                scalar_weights.extend(&experts.weights[at..][..USED]);
                device_weights.extend(&weights[row * (USED + 1)..][..USED]);
                let expected = &experts.output[(first + row) * width..][..width];
                outputs.add(expected, &found[row * 4 * width..][..width], || {
                    bounds(
                        setup,
                        block,
                        &part[row * width..][..width],
                        scalar,
                        &experts.weights[at..][..USED],
                    )
                })?;
            }
            first += rows;
        }
        report.compare(
            format!("expert weights, block {block}"),
            WEIGHTS,
            &scalar_weights,
            &device_weights,
        );
        report.compare_bounded(
            format!("expert output, block {block}"),
            OUTPUT,
            &outputs.expected,
            &outputs.found,
            &outputs.bounds,
        );
        Ok(())
    }
}
