use super::{Check, Setup};
use lwie_qwen4_metal::check::{difference, Report};
use lwie_qwen4_metal::dense_product::{Rows, Shape, MOST_ROWS};
use lwie_qwen4_metal::output::{
    best_of, parts, sampler::Settings, Candidate, Head, Scored, Selection,
};
use lwie_qwen4_metal::qwen4::WIDTH;
use lwie_qwen4_metal::reference::Stage;
use std::io;

const PASSES: [usize; 7] = [1, 2, 3, 4, 8, 11, 16];
/// Limits for the root mean square of the errors, of rows in f32 and of rows
/// rounded to BF16. The check `dense` judges the product itself against exact sums.
const EXACT: f64 = 1e-5;
const ROUNDED: f64 = 5e-3;

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    /// The head of the engine.
    Best,
    /// In registers and with one formula for every size of a pass. The odds of both
    /// kinds show what the matrix units cost in fidelity.
    Registers,
    /// With the low bits of another token for each one. This check has to fail.
    Mixed,
}

struct Best {
    kind: Kind,
    head: Head,
    sequence: usize,
}

pub fn check(setup: &Setup<'_>, kind: Kind) -> io::Result<Box<dyn Check>> {
    let (matrix, shape) = (
        setup.weights.view(setup.model.trunk.output)?,
        Shape::of(setup.model.trunk.output),
    );
    // SAFETY: no command uses the weights yet.
    let head = unsafe {
        parts::prepare(setup.device, matrix, shape.inputs)?;
        if kind == Kind::Mixed {
            let high = shape.outputs * shape.inputs / 256 * parts::HIGH_BYTES;
            matrix.bytes_mut()[high..].rotate_left(shape.inputs / 256 * parts::LOW_BYTES);
        }
        Head::new(
            setup.device,
            matrix,
            shape,
            MOST_ROWS,
            kind == Kind::Registers,
        )?
    };
    Ok(Box::new(Best {
        kind,
        head,
        sequence: 0,
    }))
}

/// The part of the odds that both selections give to the same tokens.
fn overlap(a: &[Candidate], b: &[Candidate]) -> io::Result<f64> {
    let (a, b) = (Settings::LAUNCH.odds(a)?, Settings::LAUNCH.odds(b)?);
    Ok(a.iter()
        .map(|one| {
            b.iter()
                .find(|other| other.id == one.id)
                .map_or(0.0, |other| one.odds.min(other.odds))
        })
        .sum())
}

impl Check for Best {
    /// Runs the head over every row, in passes of each size. The selection has to
    /// equal the scalar one over the same scores, also where the head skips tokens. Against the scalar scores, two
    /// tokens can swap if they are closer than the error of the product allows, and
    /// each swap is printed.
    fn stage(
        &mut self,
        setup: &Setup<'_>,
        stage: Stage<'_>,
        report: &mut Report,
    ) -> io::Result<()> {
        let Stage::OutputMix { hidden, .. } = stage else {
            return Ok(());
        };
        let (tensor, width, sequence) = (setup.model.trunk.output, WIDTH as usize, self.sequence);
        self.sequence += 1;
        let (shape, keep) = (Shape::of(tensor), Settings::LAUNCH.top_k);
        let scalar = setup.reference.logits(hidden)?;
        let scalar: Vec<_> = scalar.chunks_exact(shape.outputs).collect();
        let expected: Vec<_> = scalar
            .iter()
            .map(|scores| best_of(scores, None, keep))
            .collect();
        let best = setup
            .device
            .buffer(Selection::bytes(keep, MOST_ROWS))?
            .whole();
        for size in PASSES.into_iter().filter(|&size| size <= scalar.len()) {
            let (mut own, mut found, mut skipping, mut scores) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for pass in hidden.chunks(size * width) {
                let rows = pass.len() / width;
                let input = setup.device.buffer_of(pass)?.whole();
                let run = |scored| {
                    let mut command = setup.device.command()?;
                    self.head.encode(
                        &mut command,
                        Rows {
                            view: &input,
                            stride: width,
                        },
                        false,
                        None,
                        keep,
                        &best,
                        rows,
                        scored,
                    );
                    command.commit().wait()
                };
                run(Scored::Reachable)?;
                // SAFETY: the only command that uses the selection has ended.
                skipping
                    .extend((0..rows).flat_map(|row| unsafe { Selection::read(&best, keep, row) }));
                run(Scored::All)?;
                for row in 0..rows {
                    // SAFETY: the only command that uses the head and the selection has ended.
                    let (row, all) =
                        unsafe { (Selection::read(&best, keep, row), self.head.scores(row)) };
                    own.extend(best_of(&all, None, keep));
                    found.push(row);
                    scores.extend(all);
                }
            }

            let flat = found.concat();
            let ids = |all: &[Candidate]| all.iter().map(|one| one.id as f32).collect::<Vec<_>>();
            let values = |all: &[Candidate]| all.iter().map(|one| one.score).collect::<Vec<_>>();
            report.compare(
                format!("tokens of own scores x{size}"),
                0.0,
                &ids(&own),
                &ids(&flat),
            );
            report.compare(
                format!("their scores x{size}"),
                0.0,
                &values(&own),
                &values(&flat),
            );
            report.compare(
                format!("tokens with skipping x{size}"),
                0.0,
                &ids(&own),
                &ids(&skipping),
            );
            report.compare(
                format!("their scores with skipping x{size}"),
                0.0,
                &values(&own),
                &values(&skipping),
            );

            let (mut wanted, mut taken, mut swaps, mut shared, mut first) =
                (Vec::new(), Vec::new(), 0, 0.0, 0);
            for (row, (expected, found)) in expected.iter().zip(&found).enumerate() {
                for (place, (a, b)) in expected.iter().zip(found).enumerate() {
                    let there = scalar[row][b.id as usize];
                    wanted.push(a.score);
                    taken.push(there);
                    if a.id != b.id {
                        swaps += 1;
                        println!("swap x{size}: sequence {sequence} row {row} place {place}: token {} of {} in place of {} of {}", b.id, there, a.id, a.score);
                    }
                }
                shared += overlap(expected, found)?;
                first += usize::from(expected[0].id == found[0].id);
            }
            let rows = scalar.len();
            println!("x{size}: {swaps} of {} places differ, {first} of {rows} first tokens agree, overlap of the odds {:.6}", wanted.len(), shared / rows as f64);
            let all = scalar.concat();
            let error = difference(&all, &scores);
            println!(
                "x{size}: errors of all the scores: mean {:.1e}, largest {:.1e}",
                error.mean, error.largest
            );
            // Both scores of a swap can be off by the error of the product. The matrix
            // units take passes of more than two rows.
            let limit = if self.kind != Kind::Registers && size > 2 {
                ROUNDED
            } else {
                EXACT
            };
            report.compare_rounded(
                format!("scalar scores of the best x{size}"),
                2.0 * limit,
                &wanted,
                &taken,
            );
        }
        Ok(())
    }
}
