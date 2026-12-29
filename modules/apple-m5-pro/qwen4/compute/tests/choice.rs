//! The choice of 512 blocks of tokens on Apple silicon, against a scalar form.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use lwie_qwen4_metal::attention::choice::{chooses, Choice, Scoring, Seen};
use lwie_qwen4_metal::attention::{
    Cache, Form, Kernels, Products, Rows, Step, INDEX_QUERY_WIDTH, INDEX_WIDTH, KEY_WIDTH,
    OUTPUT_WIDTH, QUERY_WIDTH, ROWS,
};
use lwie_qwen4_metal::metal::{Buffer, Device, HARDWARE};

const BLOCK: usize = 7;
const BUDGET: usize = 512;
/// Rows of the text stand between wrong guesses.
const TREE: [Option<usize>; 12] = [
    None,
    None,
    Some(1),
    Some(1),
    Some(3),
    Some(3),
    Some(5),
    Some(5),
    Some(7),
    Some(7),
    Some(9),
    Some(0),
];

/// Values around zero, the same ones for the same seed.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mixed = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (mixed >> 40) as f32 / (1 << 23) as f32 - 1.0
    }

    fn take(&mut self, count: usize) -> Vec<f32> {
        (0..count).map(|_| self.next()).collect()
    }
}

fn bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// A product in the order of sums that the reference states.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; 16];
    a.iter()
        .zip(b)
        .enumerate()
        .for_each(|(i, (a, b))| lanes[i % 16] += a * b);
    lanes.iter().fold(0.0, |sum, lane| sum + lane)
}

fn rotation(position: usize) -> [f32; 64] {
    let mut values = [0.0; 64];
    for pair in 0..32 {
        let angle = position as f64 * 1e7_f64.powf(-2.0 * pair as f64 / 64.0);
        (values[pair], values[32 + pair]) = (angle.cos() as f32, angle.sin() as f32);
    }
    values
}

fn norm_and_rotate(head: &mut [f32], weights: &[f32], position: usize) {
    let scale = 1.0 / (dot(head, head) / head.len() as f32 + 1e-6).sqrt();
    head.iter_mut()
        .zip(weights)
        .for_each(|(value, weight)| *value = *value * scale * weight);
    let turn = rotation(position);
    for pair in 0..32 {
        let (x, y) = (head[pair], head[pair + 32]);
        (head[pair], head[pair + 32]) = (
            x * turn[pair] - y * turn[32 + pair],
            x * turn[32 + pair] + y * turn[pair],
        );
    }
}

fn score(queries: &[f32], key: &[u16; INDEX_WIDTH]) -> f32 {
    let key = key.map(|bits| f32::from_bits(u32::from(bits) << 16));
    queries
        .as_chunks::<INDEX_WIDTH>()
        .0
        .iter()
        .fold(0.0, |sum, query| sum + dot(query, &key).max(0.0))
        * (1.0 / 128.0_f32.sqrt())
}

/// The best blocks in the order of the text, and the block after the last one.
fn best(scores: &[f32]) -> Vec<u16> {
    let mut order: Vec<_> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(BUDGET);
    order.sort_unstable();
    order.push(scores.len());
    order.into_iter().map(|block| block as u16).collect()
}

/// Stored keys for a history. Every second one is one of a few, so whole groups
/// of blocks have equal scores, and some group stands across the last place.
fn history(noise: &mut Noise, blocks: usize) -> Vec<[u16; INDEX_WIDTH]> {
    let mut key = || std::array::from_fn(|_| bf16(noise.next()));
    let shared: [[u16; INDEX_WIDTH]; 40] = std::array::from_fn(|_| key());
    (0..blocks)
        .map(|block| {
            if block % 2 == 0 {
                shared[block * 7919 % 40]
            } else {
                key()
            }
        })
        .collect()
}

/// Scores and lists the blocks of a pass of `count` rows, and of other rows as a
/// prompt. Exact scores have the bits of the scalar ones. Without a `scoring` the
/// pass chooses its own.
fn agrees_over(tokens: u32, count: usize, scoring: Option<Scoring>, macros: &[(&str, i64)]) {
    let device = Device::open().unwrap();
    if scoring != Some(Scoring::Exact) && device.name() != HARDWARE {
        return;
    }
    let mut choice = Choice::compile(&device, macros).unwrap();
    choice.set_scoring(scoring);
    let mut cache = Cache::new(&device).unwrap();
    let mut noise = Noise(7);
    let rows = Rows::new(tokens, &TREE[..count]);
    cache.prepare(&device, &rows).unwrap();
    let mut keys = history(&mut noise, tokens as usize / 4);
    let index = noise.take(TREE.len() * INDEX_WIDTH);
    let raw = noise.take(TREE.len() * INDEX_QUERY_WIDTH);
    let norms = [(); 2].map(|()| {
        noise
            .take(INDEX_WIDTH)
            .iter()
            .map(|value| 1.0 + value / 4.0)
            .collect::<Vec<_>>()
    });
    // SAFETY: no command uses the cache yet.
    unsafe {
        cache.write_block_keys(BLOCK, 0, &keys).unwrap();
        cache.index_rows(BLOCK).unwrap().write(0, &index);
    }
    let [query_norm, key_norm] = norms
        .each_ref()
        .map(|norm| device.buffer_of(norm).unwrap().whole());
    let run = |choice: &mut Choice, cache: &Cache, seen: Seen<'_>, raw: &[f32]| {
        choice.prepare(&device, seen).unwrap();
        let queries = device.buffer_of(raw).unwrap().whole();
        let mut command = device.command().unwrap();
        choice
            .score(
                &mut command,
                cache,
                BLOCK,
                seen,
                &queries,
                [&query_norm, &key_norm],
            )
            .unwrap();
        command.barrier();
        choice.select(&mut command, cache, BLOCK, seen);
        command.commit().wait().unwrap();
    };
    let queries_at = |raw: &[f32], position: usize| {
        let mut queries = raw.to_vec();
        queries
            .as_chunks_mut::<INDEX_WIDTH>()
            .0
            .iter_mut()
            .for_each(|query| norm_and_rotate(query, &norms[0], position));
        queries
    };

    let seen = Seen::Pass(&rows);
    run(&mut choice, &cache, seen, &raw);
    let mut cut = 0;
    for (row, raw) in raw.as_chunks::<INDEX_QUERY_WIDTH>().0[..count]
        .iter()
        .enumerate()
    {
        // The blocks that the path completes. The raw keys before the pass are zeros.
        let mut seen_keys = keys.clone();
        for depth in (0..rows.path(row).len()).filter(|depth| (tokens as usize + depth) % 4 == 3) {
            let mut key = vec![0.0; INDEX_WIDTH];
            for &member in &rows.path(row)[(depth + 1).saturating_sub(4)..=depth] {
                key.iter_mut()
                    .zip(&index[member * INDEX_WIDTH..])
                    .for_each(|(sum, value)| *sum += value);
            }
            key.iter_mut().for_each(|value| *value *= 0.25);
            norm_and_rotate(&mut key, &norms[1], tokens as usize + depth - 3);
            seen_keys.push(std::array::from_fn(|i| bf16(key[i])));
        }
        let queries = queries_at(raw, rows.position(row) as usize);
        let scores: Vec<_> = seen_keys.iter().map(|key| score(&queries, key)).collect();
        let expected = best(&scores);
        // SAFETY: every command has ended.
        let found = unsafe { choice.scored(row, scores.len()) };
        // The near way computes the exact scores of a few blocks alone.
        let wrong: Vec<_> = (0..scores.len())
            .filter(|&block| {
                scoring == Some(Scoring::Exact) && found[block].to_bits() != scores[block].to_bits()
            })
            .collect();
        assert!(
            wrong.is_empty(),
            "row {row} of {count} after {tokens} tokens: {} scores differ, at {:?}, {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(8)],
            wrong.first().map(|&block| (found[block], scores[block]))
        );
        // SAFETY: every command has ended.
        assert_eq!(
            unsafe { choice.list(seen, row) },
            expected,
            "row {row} after {tokens} tokens"
        );
        let last = expected[..BUDGET]
            .iter()
            .map(|&block| scores[usize::from(block)])
            .fold(f32::INFINITY, f32::min);
        let equal = |blocks: &mut dyn Iterator<Item = usize>| {
            blocks.filter(|&block| scores[block] == last).count()
        };
        cut += usize::from(
            equal(&mut (0..scores.len()))
                > equal(&mut expected[..BUDGET].iter().map(|&block| block.into())),
        );
    }
    assert!(
        count < TREE.len() || cut > 0,
        "no group of equal scores stands across the last place"
    );

    // Rows of a prompt read all their blocks from the extents.
    const COUNT: usize = 21;
    keys.truncate(keys.len() - 3);
    let first = keys.len() * 4 - COUNT;
    let mut raw = noise.take(COUNT * INDEX_QUERY_WIDTH);
    // This row scores zero for every block.
    raw[3 * INDEX_QUERY_WIDTH..4 * INDEX_QUERY_WIDTH].fill(0.0);
    let turns: Vec<_> = (0..COUNT).flat_map(|row| rotation(first + row)).collect();
    let turns = device.buffer_of(&turns).unwrap().whole();
    let seen = Seen::Prompt {
        first: first as u32,
        rows: COUNT,
        rotations: &turns,
    };
    run(&mut choice, &cache, seen, &raw);
    for (row, raw) in raw.as_chunks::<INDEX_QUERY_WIDTH>().0.iter().enumerate() {
        let queries = queries_at(raw, first + row);
        let scores: Vec<_> = keys[..(first + row + 1) / 4]
            .iter()
            .map(|key| score(&queries, key))
            .collect();
        // SAFETY: every command has ended.
        assert_eq!(
            unsafe { choice.list(seen, row) },
            best(&scores),
            "prompt row {row} after {first} tokens"
        );
    }
}

#[test]
fn the_chosen_blocks_equal_the_scalar_choice() {
    for (tokens, count, macros) in [
        (2064, 12, &[][..]),
        (4095, 1, &[]),
        (4097, 3, &[]),
        (9994, 12, &[]),
        (9994, 12, &[("SCORERS", 4), ("COUNTERS", 16)]),
        (9994, 12, &[("COUNTERS", 8), ("RUN_BLOCKS", 512)]),
        (33_001, 1, &[]),
        (33_001, 5, &[]),
        (33_001, 12, &[]),
        (9994, 12, &[("CROSSED", 0)]),
        (33_001, 3, &[("CROSSED", 0)]),
    ] {
        agrees_over(tokens, count, Some(Scoring::Exact), macros);
    }
}

#[test]
fn the_matrix_units_leave_the_scalar_choice() {
    for (tokens, count, macros) in [
        (2064, 12, &[][..]),
        (4095, 1, &[]),
        (9994, 12, &[]),
        (9994, 5, &[("NEAR_ROWS", 4)]),
        (33_001, 12, &[]),
    ] {
        agrees_over(tokens, count, Some(Scoring::Near), macros);
        agrees_over(tokens, count, Some(Scoring::Sifted), macros);
    }
    for (tokens, macros) in [
        (33_001, [("BESIDE", 4), ("SET", 8)]),
        (9994, [("BESIDE", 8), ("SET", 4)]),
    ] {
        agrees_over(tokens, 12, Some(Scoring::Sifted), &macros);
    }
    // Near scores for the pass, and then exact ones for the prompt.
    agrees_over(33_001, 12, None, &[]);
}

#[test]
#[ignore = "allocates 1.5 GB of keys and values"]
fn the_chosen_blocks_equal_the_scalar_choice_in_a_full_context() {
    for scoring in [Scoring::Exact, Scoring::Near, Scoring::Sifted] {
        agrees_over(131_060, 12, Some(scoring), &[]);
    }
}

/// Below and above the length from which the sifted choice counts its peaks first. A
/// missing wait between SIMD groups can pass here on the device: the emulator shows it
/// with `EMU_APART` (journal QWEN4-95).
#[test]
fn every_way_chooses_the_same_blocks_each_time() {
    const COUNT: usize = 64;
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        return;
    }
    let norm = device.buffer_of(&[1.0_f32; INDEX_WIDTH]).unwrap().whole();
    for tokens in [2_600, 9_000, 15_000, 24_000] {
        let mut noise = Noise(tokens as u64);
        let mut cache = Cache::new(&device).unwrap();
        cache
            .prepare(&device, &Rows::chain(tokens as u32 - 1, 1))
            .unwrap();
        // SAFETY: no command uses the cache yet.
        unsafe {
            cache
                .write_block_keys(BLOCK, 0, &history(&mut noise, tokens / 4))
                .unwrap()
        };
        let first = tokens - COUNT;
        let turns: Vec<_> = (0..COUNT).flat_map(|row| rotation(first + row)).collect();
        let turns = device.buffer_of(&turns).unwrap().whole();
        let seen = Seen::Prompt {
            first: first as u32,
            rows: COUNT,
            rotations: &turns,
        };
        let [mut exact, mut near, mut sifted] = [Scoring::Exact, Scoring::Near, Scoring::Sifted]
            .map(|scoring| Choice::new(&device).unwrap().always(scoring));
        for round in 0..40 {
            let queries = device
                .buffer_of(&noise.take(COUNT * INDEX_QUERY_WIDTH))
                .unwrap()
                .whole();
            let [expected, near, sifted] = [&mut exact, &mut near, &mut sifted].map(|choice| {
                choice.prepare(&device, seen).unwrap();
                let mut command = device.command().unwrap();
                choice
                    .score(&mut command, &cache, BLOCK, seen, &queries, [&norm; 2])
                    .unwrap();
                command.barrier();
                choice.select(&mut command, &cache, BLOCK, seen);
                command.commit().wait().unwrap();
                // SAFETY: the command has ended.
                (0..COUNT)
                    .map(|row| unsafe { choice.list(seen, row) })
                    .collect::<Vec<_>>()
            });
            for (name, found) in [("near", near), ("sifted", sifted)] {
                let wrong: Vec<_> = (0..COUNT)
                    .filter(|&row| found[row] != expected[row])
                    .collect();
                assert!(
                    wrong.is_empty(),
                    "{name}, {tokens} tokens, round {round}: rows {wrong:?} choose other blocks"
                );
            }
        }
    }
}

/// The same for the rows of a pass, which also see the blocks that it completes itself.
#[test]
fn every_way_chooses_the_same_blocks_in_passes() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        return;
    }
    let norm = device.buffer_of(&[1.0_f32; INDEX_WIDTH]).unwrap().whole();
    let mut ways: Vec<_> = [
        (Scoring::Exact, &[][..]),
        (Scoring::Near, &[]),
        (Scoring::Sifted, &[]),
        (Scoring::Sifted, &[("SET", 8)]),
    ]
    .into_iter()
    .map(|(scoring, macros)| Choice::compile(&device, macros).unwrap().always(scoring))
    .collect();
    for tokens in [2_070, 9_001, 24_002, 40_003] {
        let mut noise = Noise(tokens as u64);
        let mut cache = Cache::new(&device).unwrap();
        cache
            .prepare(&device, &Rows::chain(tokens as u32, ROWS))
            .unwrap();
        // SAFETY: no command uses the cache yet.
        unsafe {
            cache
                .write_block_keys(BLOCK, 0, &history(&mut noise, tokens / 4))
                .unwrap()
        };
        for (count, tree) in [
            (1, false),
            (2, false),
            (3, true),
            (4, false),
            (5, true),
            (8, false),
            (12, true),
            (16, false),
        ] {
            let rows = if tree {
                Rows::new(tokens as u32, &TREE[..count])
            } else {
                Rows::chain(tokens as u32, count)
            };
            cache.prepare(&device, &rows).unwrap();
            // SAFETY: every command has ended.
            unsafe {
                cache
                    .index_rows(BLOCK)
                    .unwrap()
                    .write(0, &noise.take(count * INDEX_WIDTH))
            };
            for round in 0..4 {
                let queries = device
                    .buffer_of(&noise.take(count * INDEX_QUERY_WIDTH))
                    .unwrap()
                    .whole();
                let seen = Seen::Pass(&rows);
                let lists: Vec<Vec<_>> = ways
                    .iter_mut()
                    .map(|choice| {
                        choice.prepare(&device, seen).unwrap();
                        let mut command = device.command().unwrap();
                        choice
                            .score(&mut command, &cache, BLOCK, seen, &queries, [&norm; 2])
                            .unwrap();
                        command.barrier();
                        choice.select(&mut command, &cache, BLOCK, seen);
                        command.commit().wait().unwrap();
                        // SAFETY: the command has ended.
                        (0..count)
                            .map(|row| unsafe { choice.list(seen, row) })
                            .collect()
                    })
                    .collect();
                for (way, found) in lists.iter().enumerate().skip(1) {
                    let wrong: Vec<_> = (0..count)
                        .filter(|&row| found[row] != lists[0][row])
                        .collect();
                    assert!(wrong.is_empty(), "way {way}, {tokens} tokens, {count} rows, round {round}: rows {wrong:?} choose other blocks");
                }
            }
        }
    }
}

/// FP16, with ties to the even value, for values in its range.
fn fp16(value: f32) -> f32 {
    let step =
        2.0_f32.powi((value.abs().max(f32::MIN_POSITIVE).log2().floor() as i32).max(-14) - 10);
    (value / step).round_ties_even() * step
}

#[test]
fn near_scores_keep_their_bound() {
    keep_their_bound(Scoring::Near, 4096.0, |query| {
        f32::from_bits(u32::from(bf16(query)) << 16)
    });
    keep_their_bound(Scoring::Sifted, 65536.0, fp16);
}

/// Metal states no bound for the error of the matrix units, and the choice allows them
/// one `allowed`th of the lengths of query and key. They have to stay far below it. The
/// whole bound has to hold for every block, and to leave few of them open.
fn keep_their_bound(scoring: Scoring, allowed: f64, rounded: impl Fn(f32) -> f32) {
    const ROWS_READ: usize = 64;
    const BLOCKS: usize = 8192;
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        return;
    }
    let mut choice = Choice::compile(&device, &[]).unwrap().always(scoring);
    let mut cache = Cache::new(&device).unwrap();
    let mut noise = Noise(11);
    let first = BLOCKS * 4 - ROWS_READ;
    cache
        .prepare(&device, &Rows::chain(BLOCKS as u32 * 4 - 1, 1))
        .unwrap();
    let keys: Vec<[u16; INDEX_WIDTH]> = (0..BLOCKS)
        .map(|_| std::array::from_fn(|_| bf16(noise.next())))
        .collect();
    let raw = noise.take(ROWS_READ * INDEX_QUERY_WIDTH);
    // SAFETY: no command uses the cache yet.
    unsafe { cache.write_block_keys(BLOCK, 0, &keys).unwrap() };
    let norm = device.buffer_of(&[1.0_f32; INDEX_WIDTH]).unwrap().whole();
    let turns: Vec<_> = (0..ROWS_READ)
        .flat_map(|row| rotation(first + row))
        .collect();
    let turns = device.buffer_of(&turns).unwrap().whole();
    let seen = Seen::Prompt {
        first: first as u32,
        rows: ROWS_READ,
        rotations: &turns,
    };
    choice.prepare(&device, seen).unwrap();
    let mut command = device.command().unwrap();
    choice
        .score(
            &mut command,
            &cache,
            BLOCK,
            seen,
            &device.buffer_of(&raw).unwrap().whole(),
            [&norm; 2],
        )
        .unwrap();
    command.commit().wait().unwrap();

    let value = |bits: u16| f64::from(f32::from_bits(u32::from(bits) << 16));
    let length = |values: &mut dyn Iterator<Item = f64>| {
        values.map(|value| value * value).sum::<f64>().sqrt()
    };
    let (mut units, mut whole, mut open) = (0.0_f64, 0.0_f64, 0);
    for (row, raw) in raw
        .as_chunks::<INDEX_QUERY_WIDTH>()
        .0
        .iter()
        .enumerate()
        .step_by(9)
    {
        let mut queries = raw.to_vec();
        queries
            .as_chunks_mut::<INDEX_WIDTH>()
            .0
            .iter_mut()
            .for_each(|query| norm_and_rotate(query, &[1.0; INDEX_WIDTH], first + row));
        // SAFETY: the command has ended.
        let (near, margins) = unsafe { choice.near_scores(row, BLOCKS) };
        let mut last = near.clone();
        last.sort_by(|a, b| b.total_cmp(a));
        for (block, key) in keys.iter().enumerate() {
            let key_length = length(&mut key.iter().map(|&bits| value(bits)));
            let (mut expected, mut room) = (0.0, 0.0);
            for query in queries.as_chunks::<INDEX_WIDTH>().0 {
                let rounded = query.map(|query| f64::from(rounded(query)));
                expected += rounded
                    .iter()
                    .zip(key)
                    .map(|(query, &key)| query * value(key))
                    .sum::<f64>()
                    .max(0.0);
                room += length(&mut rounded.into_iter()) * key_length;
            }
            let near = f64::from(near[block]);
            units = units.max((near * 128.0_f64.sqrt() - expected).abs() / room);
            whole = whole
                .max((near - f64::from(score(&queries, key))).abs() / f64::from(margins[block]));
            open += usize::from(
                (near - f64::from(last[BUDGET - 1])).abs() <= f64::from(2.0 * margins[block]),
            );
        }
    }
    println!("{scoring:?}, units: {units:.2e} of the lengths, whole bound: {whole:.3} of it, open: {} of {BLOCKS} blocks a row", open / 8);
    assert!(
        units < 1.0 / allowed / 16.0,
        "the matrix units err by {units} of the lengths"
    );
    assert!(whole < 0.5, "a near score is off by {whole} of its bound");
}

struct Bench {
    device: Device,
    kernels: Kernels,
    choice: Choice,
    norm: Buffer,
}

impl Bench {
    fn new(macros: &[(&str, i64)]) -> Self {
        let device = Device::open().unwrap();
        let weights: Vec<_> = Noise(3)
            .take(256)
            .iter()
            .map(|value| 1.0 + value / 4.0)
            .collect();
        Self {
            kernels: Kernels::compile(&device, macros)
                .unwrap()
                .always(Form::Registers { heads: 1 }),
            choice: Choice::compile(&device, macros).unwrap(),
            norm: device.buffer_of(&weights).unwrap(),
            device,
        }
    }

    /// The scores and the list of a row of the last pass.
    fn scored_and_listed(&self, rows: &Rows, row: usize) -> (Vec<f32>, Vec<u16>) {
        let blocks = (rows.position(row) as usize + 1) / 4;
        // SAFETY: every command has ended.
        unsafe {
            (
                if blocks > BUDGET {
                    self.choice.scored(row, blocks)
                } else {
                    Vec::new()
                },
                self.choice.list(Seen::Pass(rows), row),
            )
        }
    }

    /// A cache with the first `count` tokens of the text.
    fn fill(&mut self, count: u32) -> Cache {
        let mut cache = Cache::new(&self.device).unwrap();
        for first in (0..count).step_by(ROWS) {
            let rows = Rows::chain(first, ROWS.min((count - first) as usize));
            let read: Vec<_> = (u64::from(first)..).take(rows.count()).collect();
            self.pass(&mut cache, &rows, &read, chooses(&rows));
        }
        cache
    }

    /// Runs a pass whose rows read `read`, keeps the path of the last row and
    /// gives the rows of the output, from the choice or from the whole history.
    fn pass(&mut self, cache: &mut Cache, rows: &Rows, read: &[u64], chosen: bool) -> Vec<f32> {
        let mut joined: [Vec<f32>; 5] = Default::default();
        for &token in read {
            let mut noise = Noise(token.wrapping_mul(0x5851_f42d_4c95_7f2d));
            let widths = [
                QUERY_WIDTH,
                KEY_WIDTH,
                KEY_WIDTH,
                INDEX_WIDTH,
                INDEX_QUERY_WIDTH,
            ];
            joined
                .iter_mut()
                .zip(widths)
                .for_each(|(all, width)| all.extend(noise.take(width)));
        }
        let device = &self.device;
        cache.prepare(device, rows).unwrap();
        // SAFETY: every earlier command has ended.
        unsafe { cache.index_rows(BLOCK).unwrap().write(0, &joined[3]) };
        let [queries_in, keys, values, index_queries] =
            [0, 1, 2, 4].map(|part| device.buffer_of(&joined[part]).unwrap().whole());
        let [queries, output] =
            [(); 2].map(|()| device.buffer(ROWS * OUTPUT_WIDTH * 4).unwrap().whole());
        let norm = self.norm.whole();
        let step = Step {
            cache,
            block: BLOCK,
            rows,
            queries: &queries,
            products: Products {
                queries: &queries_in,
                keys: &keys,
                values: &values,
            },
        };
        let mut command = device.command().unwrap();
        self.kernels.store(&mut command, &step, [&norm; 3]).unwrap();
        if chosen {
            let seen = Seen::Pass(rows);
            self.choice.prepare(device, seen).unwrap();
            self.choice
                .score(&mut command, cache, BLOCK, seen, &index_queries, [&norm; 2])
                .unwrap();
            command.barrier();
            self.choice.select(&mut command, cache, BLOCK, seen);
            command.barrier();
            self.choice
                .attend(&self.kernels, &mut command, &step, &output);
        } else {
            command.barrier();
            self.kernels.attend(&mut command, &step, &output);
        }
        command.barrier();
        self.kernels
            .keep(&mut command, cache, rows, rows.count() - 1);
        command.commit().wait().unwrap();
        // SAFETY: the command has ended.
        unsafe { output.read(0, rows.count() * OUTPUT_WIDTH) }
    }
}

/// The rows of trees and chains in the matrix units, against the same rows in
/// registers. Queries and weights are in BF16, so they agree within 5e-3. A row
/// has the bits of its plain step, whatever the other rows are.
#[test]
fn the_matrix_units_attend_to_the_chosen_blocks() {
    let mut registers = Bench::new(&[]);
    if registers.device.name() != HARDWARE {
        return;
    }
    // Lists of a few blocks, of all the places, and across two extents.
    for (start, parts) in [(1_u32, 1), (30, 2), (700, 4), (2046, 8), (4091, 4)] {
        let mut units = Bench::new(&[]);
        units.kernels = units.kernels.always(Form::Units { parts });
        let read = Vec::from_iter(9000_u64..9012);
        // The sums of the parts have room for rows times parts up to 64.
        for tree in [&TREE[..], &TREE[..1], &TREE[..5]]
            .into_iter()
            .filter(|tree| parts * tree.len() <= 64)
        {
            let rows = Rows::new(start, tree);
            let [mut cache, mut twin] = [(); 2].map(|()| registers.fill(start));
            let expected = registers.pass(&mut cache, &rows, &read[..tree.len()], true);
            let found = units.pass(&mut twin, &rows, &read[..tree.len()], true);
            for (row, (expected, found)) in expected
                .chunks(OUTPUT_WIDTH)
                .zip(found.chunks(OUTPUT_WIDTH))
                .enumerate()
            {
                let size = expected.iter().map(|value| value * value).sum::<f32>();
                let error = expected
                    .iter()
                    .zip(found)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>();
                assert!(
                    (error / size).sqrt() < 5e-3,
                    "row {row} of {} after {start} tokens in {parts} parts: {}",
                    tree.len(),
                    (error / size).sqrt()
                );
            }
        }
    }
}

/// Other machines may get smaller groups.
#[test]
fn the_supported_machine_gets_the_largest_groups() {
    let bench = Bench::new(&[]);
    let (attend, select) = (bench.kernels.simds(), bench.choice.simds());
    println!(
        "{}: {attend} SIMD groups attend, {select} choose blocks",
        bench.device.name()
    );
    if bench.device.name() == HARDWARE {
        assert_eq!([attend, select], [32; 2]);
    }
}

#[test]
fn a_choice_of_every_token_has_the_bits_of_the_whole_history() {
    for (macros, heads) in [
        (&[][..], 1),
        (&[], 2),
        (&[("SIMDS", 16), ("COUNTERS", 16)], 1),
        (&[("COUNTERS", 8)], 1),
    ] {
        let mut bench = Bench::new(macros);
        bench.kernels = bench.kernels.always(Form::Registers { heads });
        let [mut whole, mut chosen] = [(); 2].map(|()| Cache::new(&bench.device).unwrap());
        for start in [0, 16, 32] {
            let rows = Rows::chain(start, 16);
            assert!(!chooses(&rows));
            let read: Vec<_> = (start.into()..u64::from(start) + 16).collect();
            assert!(
                bench.pass(&mut whole, &rows, &read, false)
                    == bench.pass(&mut chosen, &rows, &read, true),
                "{macros:?}"
            );
        }
        let (rows, read) = (Rows::new(48, &TREE), Vec::from_iter(1000..1012));
        assert!(
            bench.pass(&mut whole, &rows, &read, false)
                == bench.pass(&mut chosen, &rows, &read, true),
            "{macros:?}"
        );
    }
}

#[test]
fn a_row_of_a_tree_has_the_bits_of_plain_steps_past_the_budget() {
    for form in [Form::Registers { heads: 1 }, Form::Units { parts: 4 }] {
        let mut bench = Bench::new(&[]);
        let units = form != Form::Registers { heads: 1 };
        if units && bench.device.name() != HARDWARE {
            return;
        }
        bench.kernels = bench.kernels.always(form);
        // The rows reach the 513th block, and the second extent.
        for start in [2046_u32, 4091] {
            let (rows, read) = (Rows::new(start, &TREE), Vec::from_iter(9000_u64..9012));
            let mut cache = bench.fill(start);
            let tree = bench.pass(&mut cache, &rows, &read, true);
            let chosen = [10, 11].map(|row| bench.scored_and_listed(&rows, row));
            for (row, chosen) in [10, 11].into_iter().zip(chosen) {
                let (mut plain, mut output) = (bench.fill(start), Vec::new());
                for (depth, &row) in rows.path(row).iter().enumerate() {
                    let step = Rows::chain(start + depth as u32, 1);
                    // The units attend to a whole history in another kernel.
                    output =
                        bench.pass(&mut plain, &step, &read[row..=row], units || chooses(&step));
                }
                let step = Rows::chain(start + rows.path(row).len() as u32 - 1, 1);
                if units || chooses(&step) {
                    let (scores, list) = bench.scored_and_listed(&step, 0);
                    let wrong: Vec<_> = (0..scores.len())
                        .filter(|&block| scores[block].to_bits() != chosen.0[block].to_bits())
                        .collect();
                    assert!(wrong.is_empty(), "{form:?}, row {row} after {start} tokens: the scores of blocks {wrong:?} differ, {:?}", wrong.first().map(|&block| (chosen.0[block], scores[block])));
                    assert_eq!(list, chosen.1, "{form:?}, row {row} after {start} tokens");
                }
                assert!(
                    output == tree[row * OUTPUT_WIDTH..][..OUTPUT_WIDTH],
                    "{form:?}, row {row} after {start} tokens"
                );
            }
        }
    }
}
