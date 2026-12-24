use super::{Check, Setup};
use lwie_qwen4_metal::attention::{Cache, Form, Kernels, Products, Rows, Step, ATTENDED, INDEX_WIDTH, KEY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH, ROWS};
use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::metal::{Buffer, Device, View};
use lwie_qwen4_metal::qwen4::{self, Attention, Mixer, ATTENTION_INTERVAL, WIDTH};
use lwie_qwen4_metal::reference::{KeyValues, Stage, Stored};
use std::io;

/// The root mean square of the errors in registers, where only the order of the sums
/// and the exponential differ. No value may miss by ten times that. The f32 reference
/// is itself about as far from rows in f64, which the check prints.
const LIMIT: f64 = 1e-5;
/// The same with queries and weights in BF16. Each value has a bound of its own.
const ROUNDED: f64 = 5e-3;
/// The most that the nearest BF16 value is away, as a share of the value.
const HALF: f64 = 1.0 / 256.0;
const HEAD: usize = qwen4::HEAD as usize;
/// Rotated pairs of a head, and the base of their angles.
const PAIRS: usize = 32;
const ROPE_BASE: f64 = 1e7;
/// Rows of the passes, in turn. Every second pass is a tree in which half of the
/// rows are wrong guesses.
const PASSES: [usize; 7] = [1, 2, 4, 8, 16, 16, 8];

/// What the check runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Registers,
    /// Every form of the matrix units.
    Units,
    /// A kernel that writes zeros. It has to fail.
    Zeros,
    /// Each row stores the values of the token before its own. It has to fail.
    Late,
}

/// A name, the macros of the kernels and their form.
type Arm = (&'static str, &'static [(&'static str, i64)], Form);
const fn units(queries: usize, parts: usize) -> Form {
    Form::Units { queries, parts }
}
/// The second one tells what fast math and its exponential cost in precision.
const REGISTERS: [Arm; 2] = [("kernel", &[], Form::Registers), ("safe math", &[("PRECISE", 1)], Form::Registers)];
const UNITS: [Arm; 4] = [("8x1", &[], units(8, 1)), ("16x1", &[], units(16, 1)), ("8x4", &[], units(8, 4)), ("16x4", &[], units(16, 4))];

struct Blocks {
    kind: Kind,
    kernels: Vec<(&'static str, Kernels)>,
    queries_in: Buffer,
    keys_in: Buffer,
    values_in: Buffer,
    queries: Buffer,
    output: Buffer,
}

pub fn check(setup: &Setup<'_>, kind: Kind) -> io::Result<Box<dyn Check>> {
    let arms: &[Arm] = match kind {
        Kind::Registers => &REGISTERS[..],
        Kind::Units => &UNITS,
        Kind::Zeros => &[("zeros", &[("ZEROS", 1)], Form::Registers)],
        Kind::Late => &REGISTERS[..1],
    };
    let rows = |width: usize| setup.device.buffer(ROWS * width * size_of::<f32>());
    Ok(Box::new(Blocks {
        kind,
        kernels: arms.iter().map(|&(name, macros, form)| Ok((name, Kernels::compile(setup.device, macros)?.always(form)))).collect::<io::Result<_>>()?,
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
        &self, kernels: &Kernels, device: &Device, cache: &mut Cache, block: usize, products: [&[f32]; 4],
        norms: [&View; 3],
    ) -> io::Result<Vec<f32>> {
        let [q, k, v, index] = products;
        let (index_width, tokens) = (INDEX_WIDTH, index.len() / INDEX_WIDTH);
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
                let late: Vec<_> = read.iter().map(|&token| if self.kind == Kind::Late { token.saturating_sub(1) } else { token }).collect();
                self.values_in.whole().write(0, &gather(v, KEY_WIDTH, &late));
                cache.index_rows(block)?.write(0, &gather(index, index_width, &read));
            }
            let (raw, queries, output) = (self.queries_in.whole(), self.queries.whole(), self.output.whole());
            let products = Products { queries: &raw, keys: &self.keys_in.whole(), values: &self.values_in.whole() };
            let mut command = device.command()?;
            let step = Step { cache, block, rows: &rows, products, queries: &queries };
            kernels.store(&mut command, &step, norms)?;
            command.barrier();
            kernels.attend(&mut command, &step, &output);
            command.barrier();
            kernels.keep(&mut command, cache, &rows, last);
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

/// The gated rows in f64, from the same products and the stored codes, and for each
/// value the most that queries and weights in BF16 move it. A rounded query moves
/// each score by `HALF` of the sizes of its terms, and the weights by twice that,
/// against the others. A weight rounds as well.
fn exact(setup: &Setup<'_>, tensors: &Attention<'_>, products: &[f32], stored: &Stored) -> io::Result<(Vec<f64>, Vec<f32>)> {
    let norm = setup.weights.view(tensors.q_norm)?;
    // SAFETY: no command writes the weights.
    let norm: Vec<f32> = unsafe { norm.read(0, HEAD) };
    let tokens = products.len() / QUERY_WIDTH;
    let row = |token: usize| {
        let (mut output, mut bounds) = (Vec::with_capacity(OUTPUT_WIDTH), Vec::with_capacity(OUTPUT_WIDTH));
        for (head, pair) in products[token * QUERY_WIDTH..][..QUERY_WIDTH].as_chunks::<{ 2 * HEAD }>().0.iter().enumerate() {
            let (raw, gates) = pair.split_at(HEAD);
            let scale = 1.0 / (raw.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / HEAD as f64 + 1e-6).sqrt();
            let mut query: Vec<_> = raw.iter().zip(&norm).map(|(&x, &weight)| f64::from(x) * scale * f64::from(weight)).collect();
            for pair in 0..PAIRS {
                let (sine, cosine) = (token as f64 * ROPE_BASE.powf(-(pair as f64) / PAIRS as f64)).sin_cos();
                let (x, y) = (query[pair], query[pair + PAIRS]);
                (query[pair], query[pair + PAIRS]) = (x * cosine - y * sine, x * sine + y * cosine);
            }
            let side = |values: &'_ [f32], at: usize| -> [f32; HEAD] {
                values[at * KEY_WIDTH + head / (OUTPUT_WIDTH / KEY_WIDTH) * HEAD..][..HEAD].try_into().expect("a head")
            };
            let (mut scores, mut moved) = (Vec::with_capacity(token + 1), 0.0_f64);
            for at in 0..=token {
                let (mut sum, mut size) = (0.0, 0.0);
                for (query, key) in query.iter().zip(side(&stored.keys, at)) {
                    let term = query * f64::from(key);
                    sum += term;
                    size += term.abs();
                }
                scores.push(sum / 16.0);
                moved = moved.max(size / 16.0 * HALF);
            }
            let highest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = scores.iter().map(|score| (score - highest).exp()).sum();
            let (mut sums, mut sizes) = ([0.0_f64; HEAD], [0.0_f64; HEAD]);
            for (at, score) in scores.iter().enumerate() {
                let weight = (score - highest).exp() / total;
                for (place, value) in side(&stored.values, at).into_iter().enumerate() {
                    let term = weight * f64::from(value);
                    sums[place] += term;
                    sizes[place] += term.abs();
                }
            }
            let share = HALF + (2.0 * moved).exp_m1();
            for (place, &gate) in gates.iter().enumerate() {
                let gate = 1.0 / (1.0 + (-f64::from(gate)).exp());
                output.push(sums[place] * gate);
                bounds.push((sizes[place] * gate * share) as f32);
            }
        }
        (output, bounds)
    };
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut rows: Vec<_> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads).map(|first| {
            let row = &row;
            scope.spawn(move || (first..tokens).step_by(threads).map(|token| (token, row(token))).collect::<Vec<_>>())
        }).collect();
        workers.into_iter().flat_map(|worker| worker.join().expect("a row in f64")).collect()
    });
    rows.sort_unstable_by_key(|(token, _)| *token);
    let (mut output, mut bounds) = (Vec::new(), Vec::new());
    for (_, (row, bound)) in rows {
        output.extend(row);
        bounds.extend(bound);
    }
    Ok((output, bounds))
}

/// Prints how far gated rows are from those in f64, over the root mean square of
/// these: the root mean square and the largest error, and the value it belongs to.
/// The slant is the part of the error that follows the values, over their size: a
/// defect that always errs to one side shows there, and rounding does not.
fn describe(name: String, exact: &[f64], found: &[f32]) {
    let size = (exact.iter().map(|value| value * value).sum::<f64>() / exact.len() as f64).sqrt();
    let errors: Vec<_> = exact.iter().zip(found).map(|(exact, &found)| (exact - f64::from(found)).abs() / size).collect();
    let mean = (errors.iter().map(|error| error * error).sum::<f64>() / errors.len() as f64).sqrt();
    let (at, largest) = errors.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).expect("rows have values");
    let slant = exact.iter().zip(found).map(|(exact, &found)| (f64::from(found) - exact) * exact).sum::<f64>() / (size * size * exact.len() as f64);
    println!(
        "{name:<32} rms {mean:.1e}  slant {slant:+.1e}  largest {largest:.1e} at token {}, head {}, where the value is {:.1}",
        at / OUTPUT_WIDTH, at % OUTPUT_WIDTH / HEAD, exact[at] / size,
    );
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
        let (q, k, v, index_keys) = (multiply(tensors.q)?, multiply(tensors.k)?, multiply(tensors.v)?, multiply(tensors.indexer_k)?);
        let norms = [
            setup.weights.view(tensors.q_norm)?, setup.weights.view(tensors.k_norm)?, setup.weights.view(tensors.indexer_k_norm)?,
        ];
        let place = block / ATTENTION_INTERVAL;
        let (reference, stored) = setup.reference.attention_with_stored(block, input, KeyValues::Int8)?
            .ok_or_else(|| io::Error::other(format!("Block {block} has no attention in the reference")))?;
        let (right, bounds) = exact(setup, tensors, &q, &stored)?;
        describe(format!("block {block}, reference"), &right, &reference.gated);
        for (name, kernels) in &self.kernels {
            let mut cache = Cache::new(setup.device)?;
            let gated = self.run(kernels, setup.device, &mut cache, place, [&q, &k, &v, &index_keys], norms)?;
            if self.kind == Kind::Units {
                let expected: Vec<_> = right.iter().map(|&value| value as f32).collect();
                report.compare_bounded(format!("block {block} units {name}"), ROUNDED, &expected, &gated, &bounds);
            } else {
                describe(format!("block {block}, {name}"), &right, &gated);
                report.compare_rounded(format!("block {block} output, {name}"), LIMIT, output, &setup.reference.multiply(tensors.output, &gated)?);
            }

            // SAFETY: every command has ended.
            let found = unsafe { cache.read(place, tokens)? };
            report.compare(format!("block {block} keys"), 0.0, &stored.keys, &found.keys);
            report.compare(format!("block {block} values"), 0.0, &stored.values, &found.values);
            if tokens >= 4 {
                let expected: Vec<_> = stored.block_keys.iter().map(|&value| bf16(value)).collect();
                report.compare(format!("block {block} index keys"), 0.0, &expected, &found.block_keys);
            }
        }
        Ok(())
    }
}
