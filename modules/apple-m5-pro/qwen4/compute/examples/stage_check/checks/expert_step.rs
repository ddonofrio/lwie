use super::{Check, Setup};
use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::expert_step::{ExpertStep, Guess, Guesses, Matrices, Mechanism, Operands, Options, Pass};
use lwie_qwen4_metal::expert_store::{ExpertFiles, Reading, Recent, Slots, ABSENT};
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

struct Steps {
    step: ExpertStep,
    store: Slots,
    matrices: Vec<Matrices>,
    turn: usize,
    differ: usize,
    guesses: Guesses,
}

pub fn check(setup: &Setup<'_>, mechanism: Mechanism, guesses: Guesses) -> io::Result<Box<dyn Check>> {
    let files = ExpertFiles::open(setup.directory, &setup.model.trunk, Reading::default())?;
    let mut store = Slots::new(setup.device, files, SLOTS, Box::new(Recent::new(SLOTS)))?;
    store.fill()?;
    let layers = &setup.model.trunk.layers;
    Ok(Box::new(Steps {
        step: ExpertStep::new(setup.device, &Options { mechanism: Some(mechanism), guesses, ..Options::default() })?,
        store,
        matrices: layers.iter().enumerate().map(|(block, layer)| {
            let own = Matrices::new(setup.weights, &layer.experts)?;
            layers.get(block + 1).map_or(Ok(own.clone()), |next| own.clone().with_next(setup.weights, &next.experts))
        }).collect::<io::Result<_>>()?,
        turn: 0,
        differ: 0,
        guesses,
    }))
}

impl Steps {
    /// Prints the places of a row where the device has another expert, with both
    /// scores. An error if they do not tie.
    fn list(&mut self, setup: &Setup<'_>, block: usize, input: &[f32], expected: &[u32], found: &[u32]) -> io::Result<()> {
        self.differ += 1;
        let (order, scores) = setup.reference.best_experts(block, input, EXPERTS as usize)?;
        for (place, (&left, &right)) in expected.iter().zip(found).enumerate().filter(|(_, (left, right))| left != right) {
            let score = |expert: u32| order.iter().position(|&one| one == expert).map_or(f32::NAN, |at| scores[at]);
            let (one, other) = (score(left), score(right));
            println!("Block {block}, place {place}: expert {left} of {one} in the reference, {right} of {other} on the device");
            // False for a score that is not a number.
            let tied = (one - other).abs() <= TIE * one.abs();
            if !tied {
                return Err(io::Error::other(format!("Block {block} chooses other experts, and their scores do not tie")));
            }
        }
        Ok(())
    }

    /// Compares the guesses for the rows of a pass. `table` is that of before it.
    fn compare_guesses(&self, setup: &Setup<'_>, block: usize, input: &[f32], table: &[u32], used: &[u32], found: &[Guess]) -> io::Result<()> {
        let all = EXPERTS as usize;
        let (order, scores) = setup.reference.best_experts(block, input, all)?;
        let next = if block + 1 < self.matrices.len() { Some(setup.reference.best_experts(block + 1, input, all)?) } else { None };
        // Another expert is right if its score in the reference ties.
        let same = |order: &[u32], scores: &[f32], place: usize, expert: u32| {
            let other = order.iter().position(|&one| one == expert).map_or(f32::NAN, |at| scores[at]);
            order[place] == expert || (scores[place] - other).abs() <= TIE * scores[place].abs()
        };
        for (row, guess) in found.iter().enumerate() {
            let span = row * all..(row + 1) * all;
            let (order, scores) = (&order[span.clone()], &scores[span.clone()]);
            let place = order.iter().position(|expert| table[block * all + *expert as usize] == ABSENT && !used.contains(expert));
            let own = match (place, guess.same) {
                (Some(place), Some((expert, _))) => same(order, scores, place, expert),
                (None, None) => true,
                _ => false,
            };
            let following = match (&next, &guess.next) {
                (Some((order, scores)), Some(guess)) => {
                    guess.iter().enumerate().all(|(place, &(expert, _))| same(&order[span.clone()], &scores[span.clone()], place, expert))
                }
                (None, None) => true,
                _ => false,
            };
            if !own || !following {
                return Err(io::Error::other(format!("Block {block}, row {row}: another guess, {guess:?}")));
            }
        }
        Ok(())
    }
}

impl Check for Steps {
    fn stage(&mut self, setup: &Setup<'_>, stage: Stage<'_>, report: &mut Report) -> io::Result<()> {
        if let Stage::OutputMix { .. } = stage {
            println!("{} rows chose other experts of equal scores. {:?}", self.differ, self.store.counters());
        }
        let Stage::Experts { block, input, experts } = stage else { return Ok(()) };
        let width = WIDTH as usize;
        let held = input.len() / width;
        let (mut scalar_weights, mut device_weights, mut scalar_rows, mut device_rows) = (vec![], vec![], vec![], vec![]);
        let mut first = 0;
        while first < held {
            let rows = PASSES[self.turn % PASSES.len()].min(held - first);
            self.turn += 1;
            let part = &input[first * width..][..rows * width];
            // The first stream then holds the output of the experts.
            let buffer = |values: &[f32]| setup.device.buffer_of(values).map(|buffer| buffer.whole());
            let (rows_in, stream_weights) = (buffer(part)?, buffer(&[1.0, 0.0, 0.0, 0.0].repeat(rows))?);
            let streams = setup.device.buffer(rows * 4 * width * 4)?.whole();
            // SAFETY: no command uses the store.
            let table = unsafe { self.store.table().read::<u32>(0, self.matrices.len() * EXPERTS as usize) };
            // SAFETY: the chain ends here, and nothing else uses the store.
            let finished = unsafe {
                let mut chain = self.step.begin(Pass { rows, session: 0, token: first }, self.step.mechanism())?;
                let operands = Operands { input: &rows_in, stream_weights: &stream_weights, streams: &streams };
                self.step.encode(&mut chain, &mut self.store, block, &self.matrices[block], operands)?;
                self.step.finish(chain, &mut self.store)?
            };
            if finished.stalled {
                return Err(io::Error::new(io::ErrorKind::TimedOut, format!("Block {block} waited too long for an expert")));
            }
            // SAFETY: every command has ended.
            let ((chosen, weights), found) = unsafe { (self.step.routes(block, rows), streams.read::<f32>(0, rows * 4 * width)) };
            if self.guesses != Guesses::Off {
                // SAFETY: every command has ended.
                let guesses = unsafe { self.step.guesses(block, rows, block + 1 < self.matrices.len()) };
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
                scalar_rows.extend(&experts.output[(first + row) * width..][..width]);
                device_rows.extend(&found[row * 4 * width..][..width]);
            }
            first += rows;
        }
        report.compare(format!("expert weights, block {block}"), WEIGHTS, &scalar_weights, &device_weights);
        report.compare_rounded(format!("expert output, block {block}"), OUTPUT, &scalar_rows, &device_rows);
        Ok(())
    }
}
