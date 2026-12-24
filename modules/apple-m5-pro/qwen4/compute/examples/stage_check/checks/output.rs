use super::{Check, Setup};
use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::dense_product::{prepare, row_class, Choice, DenseProducts, Rows, Shape, MOST_ROWS};
use lwie_qwen4_metal::output::{best_of, sampler::Settings, Candidate, Head, Selection};
use lwie_qwen4_metal::qwen4::WIDTH;
use lwie_qwen4_metal::reference::Stage;
use std::io;

const PASSES: [usize; 7] = [1, 2, 3, 4, 8, 11, 16];
/// The limits of the dense products, over the root mean square: the largest
/// error of rows in f32, and the mean one of rows rounded to BF16.
const EXACT: f64 = 1e-5;
const ROUNDED: f64 = 5e-3;

struct Best {
    products: DenseProducts,
    head: Head,
    sequence: usize,
}

pub fn check(setup: &Setup<'_>, prepared: bool) -> io::Result<Box<dyn Check>> {
    let matrix = setup.model.trunk.output;
    if prepared {
        // SAFETY: no command uses the weights yet.
        unsafe { prepare(setup.weights, &[matrix])? };
    }
    let shape = Shape::of(matrix);
    let products = DenseProducts::new(setup.device, &[(shape, false)])?;
    Ok(Box::new(Best { products, head: Head::new(setup.device, shape, MOST_ROWS)?, sequence: 0 }))
}

/// The part of the odds that both selections give to the same tokens.
fn overlap(a: &[Candidate], b: &[Candidate]) -> io::Result<f64> {
    let (a, b) = (Settings::LAUNCH.odds(a)?, Settings::LAUNCH.odds(b)?);
    Ok(a.iter().map(|one| b.iter().find(|other| other.id == one.id).map_or(0.0, |other| one.odds.min(other.odds))).sum())
}

impl Check for Best {
    /// Runs the head over every row, in passes of each size. The selection has to
    /// equal the scalar one over the same scores. Against the scalar scores, two
    /// tokens can swap if they are closer than the error of the product allows, and
    /// each swap is printed.
    fn stage(&mut self, setup: &Setup<'_>, stage: Stage<'_>, report: &mut Report) -> io::Result<()> {
        let Stage::OutputMix { hidden, .. } = stage else { return Ok(()) };
        let (tensor, width, sequence) = (setup.model.trunk.output, WIDTH as usize, self.sequence);
        self.sequence += 1;
        let (shape, matrix, keep) = (Shape::of(tensor), setup.weights.view(tensor)?, Settings::LAUNCH.top_k);
        let scalar = setup.reference.logits(hidden)?;
        let scalar: Vec<_> = scalar.chunks_exact(shape.outputs).collect();
        let expected: Vec<_> = scalar.iter().map(|scores| best_of(scores, None, keep)).collect();
        let best = setup.device.buffer(Selection::bytes(keep, MOST_ROWS))?.whole();
        for size in PASSES.into_iter().filter(|&size| size <= scalar.len()) {
            let (mut own, mut found, mut scores) = (Vec::new(), Vec::new(), Vec::new());
            for pass in hidden.chunks(size * width) {
                let rows = pass.len() / width;
                let input = setup.device.buffer_of(pass)?.whole();
                let mut command = setup.device.command()?;
                self.head.encode(&mut command, &self.products, matrix, Rows { view: &input, stride: width }, None, keep, &best, rows);
                command.commit().wait()?;
                for row in 0..rows {
                    // SAFETY: the only command that uses the head and the selection has ended.
                    let (row, all) = unsafe { (Selection::read(&best, keep, row), self.head.scores(row)) };
                    own.extend(best_of(&all, None, keep));
                    found.push(row);
                    scores.extend(all);
                }
            }

            let flat = found.concat();
            let ids = |all: &[Candidate]| all.iter().map(|one| one.id as f32).collect::<Vec<_>>();
            let values = |all: &[Candidate]| all.iter().map(|one| one.score).collect::<Vec<_>>();
            report.compare(format!("tokens of own scores x{size}"), 0.0, &ids(&own), &ids(&flat));
            report.compare(format!("their scores x{size}"), 0.0, &values(&own), &values(&flat));

            let (mut wanted, mut taken, mut swaps, mut shared, mut first) = (Vec::new(), Vec::new(), 0, 0.0, 0);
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
            // The last pass of a size can be smaller and take another kernel, with
            // an error no larger than that of the matrix units.
            let choice = Choice::new(shape, row_class(size));
            let all = scalar.concat();
            // Both scores of a swap can be off by the error of the product.
            if choice.matrix || choice.rounded {
                report.compare_rounded(format!("scores x{size}"), ROUNDED, &all, &scores);
                report.compare_rounded(format!("scalar scores of the best x{size}"), 2.0 * ROUNDED, &wanted, &taken);
            } else {
                report.compare(format!("scores x{size}"), EXACT, &all, &scores);
                report.compare(format!("scalar scores of the best x{size}"), 2.0 * EXACT, &wanted, &taken);
            }
        }
        Ok(())
    }
}
