use super::{Check, Setup};
use lwie_qwen4_metal::attention::choice::{chooses, Choice, Seen};
use lwie_qwen4_metal::attention::{
    Cache, Kernels, Products, Rows, Step, INDEX_QUERY_WIDTH, KEY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH, ROWS,
};
use lwie_qwen4_metal::check::{difference, Report};
use lwie_qwen4_metal::metal::{Buffer, Device, View};
use lwie_qwen4_metal::qwen4::{Mixer, ATTENTION_INTERVAL, WIDTH};
use lwie_qwen4_metal::reference::{KeyValues, Stage};
use std::io;

/// Only the order of the sums and the exponential differ.
const LIMIT: f64 = 1e-5;
/// Rows of the passes, in turn. Every second pass is a tree in which half of the
/// rows are wrong guesses.
const PASSES: [usize; 7] = [1, 2, 4, 8, 16, 16, 8];

struct Blocks {
    kernels: Kernels,
    choice: Choice,
    index_queries: Buffer,
    queries_in: Buffer,
    keys_in: Buffer,
    values_in: Buffer,
    queries: Buffer,
    output: Buffer,
}

pub fn check(setup: &Setup<'_>, zeros: bool) -> io::Result<Box<dyn Check>> {
    let macros: &[_] = if zeros { &[("ZEROS", 1)] } else { &[] };
    let rows = |width: usize| setup.device.buffer(ROWS * width * size_of::<f32>());
    Ok(Box::new(Blocks {
        kernels: Kernels::compile(setup.device, macros)?,
        choice: Choice::compile(setup.device, macros)?,
        index_queries: rows(INDEX_QUERY_WIDTH)?,
        queries_in: rows(QUERY_WIDTH)?,
        keys_in: rows(KEY_WIDTH)?,
        values_in: rows(KEY_WIDTH)?,
        queries: rows(OUTPUT_WIDTH)?,
        output: rows(OUTPUT_WIDTH)?,
    }))
}

/// A pass from token `committed` on: its rows, the token that each one reads, and
/// the row of the last token that stays.
fn pass(committed: usize, tokens: usize, count: usize, tree: bool) -> (Rows, Vec<usize>, usize) {
    let left = tokens - committed;
    if !tree || left < count / 2 {
        let count = count.min(left);
        return (Rows::chain(committed as u32, count), (committed..committed + count).collect(), count - 1);
    }
    // Before each token of the text, a wrong guess with the same parent. It reads
    // another token of the text.
    let parents: Vec<_> = (0..count).map(|row| (row / 2).checked_sub(1).map(|depth| 2 * depth + 1)).collect();
    let read = (0..count).map(|row| if row % 2 == 1 { committed + row / 2 } else { (committed + 7 * row) % tokens }).collect();
    (Rows::new(committed as u32, &parents), read, count - 1)
}

/// The rows of `tokens` one after the other.
fn gather(values: &[f32], width: usize, tokens: &[usize]) -> Vec<f32> {
    tokens.iter().flat_map(|token| &values[token * width..][..width]).copied().collect()
}

/// What the kernels give for the tokens of a text.
#[derive(Default)]
struct Found {
    /// The rows of the output product.
    joined: Vec<f32>,
    /// The positions that each token attended to, where a choice was made.
    selected: Vec<Option<Vec<usize>>>,
}

impl Blocks {
    /// Runs the kernels over a text. The norms are those of the queries, the keys,
    /// the index keys and the index queries.
    fn run(
        &mut self, device: &Device, cache: &mut Cache, block: usize, products: [&[f32]; 5],
        norms: [&View; 4], tokens: usize,
    ) -> io::Result<Found> {
        let [q, k, v, index, index_queries] = products;
        let index_width = index.len() / tokens;
        let (mut found, mut committed) = (Found::default(), 0);
        for (turn, count) in PASSES.into_iter().cycle().enumerate() {
            if committed == tokens {
                break;
            }
            let (rows, read, last) = pass(committed, tokens, count, turn % 2 == 1);
            cache.prepare(device, &rows)?;
            // SAFETY: every earlier command has ended.
            unsafe {
                self.queries_in.whole().write(0, &gather(q, QUERY_WIDTH, &read));
                self.keys_in.whole().write(0, &gather(k, KEY_WIDTH, &read));
                self.values_in.whole().write(0, &gather(v, KEY_WIDTH, &read));
                cache.index_rows(block)?.write(0, &gather(index, index_width, &read));
                self.index_queries.whole().write(0, &gather(index_queries, INDEX_QUERY_WIDTH, &read));
            }
            let (raw, queries, output) = (self.queries_in.whole(), self.queries.whole(), self.output.whole());
            let products = Products { queries: &raw, keys: &self.keys_in.whole(), values: &self.values_in.whole() };
            let mut command = device.command()?;
            let step = Step { cache, block, rows: &rows, products, queries: &queries };
            self.kernels.store(&mut command, &step, [norms[0], norms[1], norms[2]])?;
            let (chosen, seen) = (chooses(&rows), Seen::Pass(&rows));
            if chosen {
                self.choice.prepare(device, seen)?;
                self.choice.score(&mut command, cache, block, seen, &self.index_queries.whole(), [norms[3], norms[2]])?;
                command.barrier();
                self.choice.select(&mut command, seen);
                command.barrier();
                self.choice.attend(&mut command, &step, &output);
            } else {
                command.barrier();
                self.kernels.attend(&mut command, &step, &output);
            }
            command.barrier();
            self.kernels.keep(&mut command, cache, &rows, last);
            command.commit().wait()?;
            for &row in rows.path(last) {
                let end = rows.position(row) as usize + 1;
                // SAFETY: the command has ended.
                unsafe {
                    found.joined.extend(output.read::<f32>(row * OUTPUT_WIDTH, OUTPUT_WIDTH));
                    found.selected.push(chosen.then(|| {
                        let list = self.choice.list(seen, row);
                        list.into_iter().flat_map(|block| 4 * usize::from(block)..4 * usize::from(block) + 4)
                            .filter(|&position| position < end).collect()
                    }));
                }
            }
            committed += rows.path(last).len();
        }
        Ok(found)
    }
}

impl Check for Blocks {
    fn stage(&mut self, setup: &Setup<'_>, stage: Stage<'_>, report: &mut Report) -> io::Result<()> {
        let Stage::Mixer { block, input, .. } = stage else { return Ok(()) };
        let Mixer::Attention(tensors) = &setup.model.trunk.layers[block].mixer else { return Ok(()) };
        let tokens = input.len() / WIDTH as usize;
        let multiply = |tensor| setup.reference.multiply(tensor, input);
        let (q, k, v) = (multiply(tensors.q)?, multiply(tensors.k)?, multiply(tensors.v)?);
        let (index, index_queries) = (multiply(tensors.indexer_k)?, multiply(tensors.indexer_q)?);
        let norms = [
            setup.weights.view(tensors.q_norm)?, setup.weights.view(tensors.k_norm)?,
            setup.weights.view(tensors.indexer_k_norm)?, setup.weights.view(tensors.indexer_q_norm)?,
        ];
        let mut cache = Cache::new(setup.device)?;
        let place = block / ATTENTION_INTERVAL;
        let found = self.run(setup.device, &mut cache, place, [&q, &k, &v, &index, &index_queries], norms, tokens)?;
        let missing = || io::Error::other(format!("Block {block} has no attention in the reference"));
        let (expected, stored) = setup.reference.attention_with_stored(block, input, KeyValues::Int8Bf16)?.ok_or_else(missing)?;
        let output = setup.reference.multiply(tensors.output, &found.joined)?;
        report.compare(format!("block {block} output"), LIMIT, &expected.output, &output);
        let chosen: Vec<_> = (0..tokens).filter(|&token| found.selected[token].is_some()).collect();
        if !chosen.is_empty() {
            // One for each token that attends to other positions than the reference.
            let wrong = |&token: &usize| f32::from(u8::from(found.selected[token].as_ref() != Some(&expected.selected[token])));
            let wrong: Vec<f32> = chosen.iter().map(wrong).collect();
            report.compare(format!("block {block} choice"), 0.0, &vec![0.0; wrong.len()], &wrong);

            // What rounding the index keys does to the choice and to the output.
            let exact = setup.reference.attention(block, input, KeyValues::Int8)?.ok_or_else(missing)?;
            let moved: Vec<_> = chosen.iter().map(|&token| {
                exact.selected[token].iter().filter(|position| expected.selected[token].binary_search(position).is_err()).count() / 4
            }).collect();
            let error = difference(&exact.output, &expected.output);
            println!(
                "block {block}: with BF16 index keys {} of {} rows choose other blocks, {} blocks in all and at most {}. \
                 The output moves by {:.1e} rms and {:.1e} at most",
                moved.iter().filter(|&&count| count > 0).count(), chosen.len(),
                moved.iter().sum::<usize>(), moved.iter().max().unwrap_or(&0), error.mean, error.largest,
            );
        }

        // SAFETY: every command has ended.
        let found = unsafe { cache.read(place, tokens, 32)? };
        report.compare(format!("block {block} keys"), 0.0, &stored.keys, &found.keys);
        report.compare(format!("block {block} values"), 0.0, &stored.values, &found.values);
        if tokens >= 4 {
            report.compare(format!("block {block} index keys"), 0.0, &stored.block_keys, &found.block_keys);
        }
        Ok(())
    }
}
