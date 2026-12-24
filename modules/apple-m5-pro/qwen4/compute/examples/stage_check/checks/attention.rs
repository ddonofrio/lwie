use super::{Check, Setup};
use lwie_qwen4_metal::attention::{Cache, Kernels, Products, Rows, Step, ATTENDED, KEY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH, ROWS};
use lwie_qwen4_metal::check::Report;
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

/// The BF16 value nearest to an f32, as f32.
fn bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

impl Blocks {
    /// Runs the kernels over a text and gives the rows of the output product.
    fn run(
        &self, device: &Device, cache: &mut Cache, block: usize, products: [&[f32]; 4],
        norms: [&View; 3], tokens: usize,
    ) -> io::Result<Vec<f32>> {
        let [q, k, v, index] = products;
        let index_width = index.len() / tokens;
        let (mut joined, mut committed) = (Vec::new(), 0);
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
            }
            let (raw, queries, output) = (self.queries_in.whole(), self.queries.whole(), self.output.whole());
            let products = Products { queries: &raw, keys: &self.keys_in.whole(), values: &self.values_in.whole() };
            let mut command = device.command()?;
            let step = Step { cache, block, rows: &rows, products, queries: &queries };
            self.kernels.store(&mut command, &step, norms)?;
            command.barrier();
            self.kernels.attend(&mut command, &step, &output);
            command.barrier();
            self.kernels.keep(&mut command, cache, &rows, last);
            command.commit().wait()?;
            for &row in rows.path(last) {
                // SAFETY: the command has ended.
                joined.extend(unsafe { output.read::<f32>(row * OUTPUT_WIDTH, OUTPUT_WIDTH) });
            }
            committed += rows.path(last).len();
        }
        Ok(joined)
    }
}

impl Check for Blocks {
    fn stage(&mut self, setup: &Setup<'_>, stage: Stage<'_>, report: &mut Report) -> io::Result<()> {
        let Stage::Mixer { block, input, output } = stage else { return Ok(()) };
        let Mixer::Attention(tensors) = &setup.model.trunk.layers[block].mixer else { return Ok(()) };
        let tokens = input.len() / WIDTH as usize;
        if tokens > ATTENDED as usize {
            return Err(io::Error::other(format!("This check takes at most {ATTENDED} tokens")));
        }
        let multiply = |tensor| setup.reference.multiply(tensor, input);
        let (q, k, v, index) = (multiply(tensors.q)?, multiply(tensors.k)?, multiply(tensors.v)?, multiply(tensors.indexer_k)?);
        let norms = [
            setup.weights.view(tensors.q_norm)?, setup.weights.view(tensors.k_norm)?, setup.weights.view(tensors.indexer_k_norm)?,
        ];
        let mut cache = Cache::new(setup.device)?;
        let place = block / ATTENTION_INTERVAL;
        let joined = self.run(setup.device, &mut cache, place, [&q, &k, &v, &index], norms, tokens)?;
        report.compare(format!("block {block} output"), LIMIT, output, &setup.reference.multiply(tensors.output, &joined)?);

        // SAFETY: every command has ended.
        let found = unsafe { cache.read(place, tokens)? };
        let (_, stored) = setup.reference.attention_with_stored(block, input, KeyValues::Int8)?
            .ok_or_else(|| io::Error::other(format!("Block {block} has no attention in the reference")))?;
        report.compare(format!("block {block} keys"), 0.0, &stored.keys, &found.keys);
        report.compare(format!("block {block} values"), 0.0, &stored.values, &found.values);
        if tokens >= 4 {
            let expected: Vec<_> = stored.block_keys.iter().map(|&value| bf16(value)).collect();
            report.compare(format!("block {block} index keys"), 0.0, &expected, &found.block_keys);
        }
        Ok(())
    }
}
