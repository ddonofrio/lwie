//! The rows of a pass on every machine, and the kernels on Apple silicon.

use lwie_qwen4_metal::attention::{Rows, REGION_BYTES};

#[test]
fn a_row_sees_its_ancestors() {
    let rows = Rows::new(100, &[None, Some(0), Some(0), Some(2), None]);
    assert_eq!(
        (rows.committed(), rows.count(), rows.longest()),
        (100, 5, 103)
    );
    let paths: Vec<_> = (0..5).map(|row| rows.path(row).to_vec()).collect();
    assert_eq!(
        paths,
        [vec![0], vec![0, 1], vec![0, 2], vec![0, 2, 3], vec![4]]
    );
    assert_eq!(
        (0..5).map(|row| rows.position(row)).collect::<Vec<_>>(),
        [100, 101, 101, 102, 100]
    );
    assert_eq!(Rows::chain(3, 3), Rows::new(3, &[None, Some(0), Some(1)]));
}

#[test]
fn a_pass_that_is_no_tree_is_refused() {
    for parents in [&[][..], &[None; 17], &[Some(0)], &[None, Some(2), None]] {
        assert!(
            std::panic::catch_unwind(|| Rows::new(0, parents)).is_err(),
            "{parents:?}"
        );
    }
}

#[test]
fn a_block_takes_its_share_of_an_extent() {
    // 512 key codes, 512 value codes, four scales, and a quarter of 128 values in BF16.
    assert_eq!(REGION_BYTES, 4096 * (512 + 512 + 16 + 64));
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use lwie_qwen4_metal::attention::{
        Cache, Form, Kernels, Products, Rows, Step, ATTENDED, BLOCKS, INDEX_WIDTH, KEY_WIDTH,
        OUTPUT_WIDTH, QUERY_WIDTH, ROWS,
    };
    use lwie_qwen4_metal::check::Report;
    use lwie_qwen4_metal::decode::{from_bf16, to_bf16};
    use lwie_qwen4_metal::metal::{Buffer, Device, HARDWARE};

    const HEAD: usize = 256;
    const BLOCK: usize = 7;

    /// Values around zero, the same ones for the same seed.
    fn noise(seed: u64, count: usize, size: f32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (0..count)
            .map(|_| {
                let mut sum = 0.0;
                for _ in 0..2 {
                    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    let mixed = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    sum += (mixed >> 40) as f32 / (1 << 24) as f32 - 0.5;
                }
                sum * size
            })
            .collect()
    }

    /// The four products of the row that reads `token`.
    fn products(token: u64) -> [Vec<f32>; 4] {
        let mut keys = noise(4 * token + 1, KEY_WIDTH, 2.0);
        if token % 11 == 5 {
            // A head of zeros has a scale of zero.
            keys[HEAD..].fill(0.0);
        }
        [
            noise(4 * token, QUERY_WIDTH, 2.0),
            keys,
            noise(4 * token + 2, KEY_WIDTH, 3.0),
            noise(4 * token + 3, INDEX_WIDTH, 2.0),
        ]
    }

    /// The scalar form, in the order of sums that the reference states.
    mod scalar {
        pub fn norm(head: &mut [f32], weights: &[f32]) {
            let mut lanes = [0.0_f32; 16];
            head.iter()
                .enumerate()
                .for_each(|(i, value)| lanes[i % 16] += value * value);
            let sum = lanes.iter().fold(0.0, |sum, lane| sum + lane);
            let scale = 1.0 / (sum / head.len() as f32 + 1e-6).sqrt();
            head.iter_mut()
                .zip(weights)
                .for_each(|(value, weight)| *value = *value * scale * weight);
        }

        pub fn rotate(head: &mut [f32], position: usize) {
            for pair in 0..32 {
                let angle = position as f64 * 1e7_f64.powf(-2.0 * pair as f64 / 64.0);
                let (cos, sin) = (angle.cos() as f32, angle.sin() as f32);
                let (x, y) = (head[pair], head[pair + 32]);
                (head[pair], head[pair + 32]) = (x * cos - y * sin, x * sin + y * cos);
            }
        }

        pub fn int8(head: &mut [f32]) {
            let highest = head
                .iter()
                .fold(0.0_f32, |highest, value| highest.max(value.abs()));
            if highest > 0.0 {
                head.iter_mut().for_each(|value| {
                    *value = (*value * 127.0 / highest).round_ties_even() * (highest / 127.0)
                });
            }
        }
    }

    struct Bench {
        device: Device,
        kernels: Kernels,
        norms: [Vec<f32>; 3],
        norm_buffers: [Buffer; 3],
        /// Whether the kernels store the attended rows in BF16.
        rounded: bool,
    }

    impl Bench {
        fn new(macros: &[(&str, i64)]) -> Self {
            let device = Device::open().unwrap();
            let kernels = Kernels::compile(&device, macros).unwrap();
            let norms = [(1, HEAD), (2, HEAD), (3, INDEX_WIDTH)].map(|(seed, count)| {
                noise(900 + seed, count, 0.5)
                    .iter()
                    .map(|value| 1.0 + value)
                    .collect::<Vec<_>>()
            });
            let norm_buffers = norms.each_ref().map(|norm| device.buffer_of(norm).unwrap());
            Self {
                device,
                kernels,
                norms,
                norm_buffers,
                rounded: macros.contains(&("ROUNDED", 1)),
            }
        }

        fn always(self, form: Form) -> Self {
            Self {
                kernels: self.kernels.always(form),
                ..self
            }
        }

        /// Runs one pass, keeps the path of `last` and gives the output of every row.
        fn pass(
            &self,
            cache: &mut Cache,
            rows: &Rows,
            read: &[u64],
            last: usize,
            attend: bool,
        ) -> Vec<f32> {
            let mut joined: [Vec<f32>; 4] = Default::default();
            for &token in read {
                joined
                    .iter_mut()
                    .zip(products(token))
                    .for_each(|(all, row)| all.extend(row));
            }
            cache.prepare(&self.device, rows).unwrap();
            // SAFETY: every earlier command has ended.
            unsafe { cache.index_rows(BLOCK).unwrap().write(0, &joined[3]) };
            let [queries_in, keys, values] =
                [0, 1, 2].map(|part| self.device.buffer_of(&joined[part]).unwrap().whole());
            let [queries, output] =
                [0, 1].map(|_| self.device.buffer(ROWS * OUTPUT_WIDTH * 4).unwrap().whole());
            let norms = self.norm_buffers.each_ref().map(Buffer::whole);
            let products = Products {
                queries: &queries_in,
                keys: &keys,
                values: &values,
            };
            let mut command = self.device.command().unwrap();
            let step = Step {
                cache,
                block: BLOCK,
                rows,
                products,
                queries: &queries,
            };
            self.kernels
                .store(&mut command, &step, norms.each_ref())
                .unwrap();
            command.barrier();
            if attend {
                self.kernels.attend(&mut command, &step, &output);
                command.barrier();
            }
            self.kernels.keep(&mut command, cache, rows, last);
            command.commit().wait().unwrap();
            let count = rows.count() * OUTPUT_WIDTH;
            if self.rounded {
                // SAFETY: the command has ended.
                return unsafe { output.read(0, count) }
                    .into_iter()
                    .map(from_bf16)
                    .collect();
            }
            // SAFETY: the command has ended.
            unsafe { output.read(0, count) }
        }

        /// Stores `tokens` in chains.
        fn fill(&self, cache: &mut Cache, tokens: std::ops::Range<u64>) {
            let all: Vec<_> = tokens.clone().collect();
            for (index, read) in all.chunks(ROWS).enumerate() {
                let rows = Rows::chain((tokens.start as usize + index * ROWS) as u32, read.len());
                self.pass(cache, &rows, read, read.len() - 1, false);
            }
        }

        /// The keys, values and index keys of a text.
        fn stored(&self, text: &[u64]) -> [Vec<f32>; 3] {
            let mut stored: [Vec<f32>; 3] = Default::default();
            let mut open = vec![0.0; INDEX_WIDTH];
            for (position, &token) in text.iter().enumerate() {
                let [_, mut keys, mut values, index] = products(token);
                for head in keys.as_chunks_mut::<HEAD>().0 {
                    scalar::norm(head, &self.norms[1]);
                    scalar::rotate(head, position);
                    scalar::int8(head);
                }
                values
                    .as_chunks_mut::<HEAD>()
                    .0
                    .iter_mut()
                    .for_each(|head| scalar::int8(head));
                stored[0].extend(keys);
                stored[1].extend(values);
                open.iter_mut()
                    .zip(index)
                    .for_each(|(sum, value)| *sum += value);
                if position % 4 == 3 {
                    open.iter_mut().for_each(|value| *value *= 0.25);
                    scalar::norm(&mut open, &self.norms[2]);
                    scalar::rotate(&mut open, position - 3);
                    stored[2].extend(open.iter().map(|value| from_bf16(to_bf16(*value))));
                    open.fill(0.0);
                }
            }
            stored
        }

        /// The output of the last token of a text, with sums in f64.
        fn attended(&self, text: &[u64]) -> Vec<f32> {
            self.attended_within(text).0
        }

        /// The same, and for each value the most that queries and weights in BF16 move
        /// it. A rounded query moves each score by `HALF` of the sizes of its terms,
        /// and the weights by twice that, against the others. A weight rounds as well.
        fn attended_within(&self, text: &[u64]) -> (Vec<f32>, Vec<f32>) {
            const HALF: f64 = 1.0 / 256.0;
            let [keys, values, _] = self.stored(text);
            let [mut queries, ..] = products(text[text.len() - 1]);
            let (mut output, mut bounds) = (Vec::new(), Vec::new());
            for (head, pair) in queries
                .as_chunks_mut::<{ 2 * HEAD }>()
                .0
                .iter_mut()
                .enumerate()
            {
                let (query, gates) = pair.split_at_mut(HEAD);
                scalar::norm(query, &self.norms[0]);
                scalar::rotate(query, text.len() - 1);
                let row = |values: &[f32], token: usize| {
                    values[(2 * token + head / 8) * HEAD..][..HEAD].to_vec()
                };
                let scores: Vec<f64> = (0..text.len())
                    .map(|token| {
                        query
                            .iter()
                            .zip(row(&keys, token))
                            .map(|(a, b)| f64::from(*a) * f64::from(b))
                            .sum::<f64>()
                            / 16.0
                    })
                    .collect();
                let highest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = scores.iter().map(|score| (score - highest).exp()).sum();
                let moved = (0..text.len())
                    .map(|token| {
                        query
                            .iter()
                            .zip(row(&keys, token))
                            .map(|(a, b)| (f64::from(*a) * f64::from(b)).abs())
                            .sum::<f64>()
                            / 16.0
                            * HALF
                    })
                    .fold(0.0, f64::max);
                let share = HALF + (2.0 * moved).exp_m1();
                let (mut sums, mut sizes) = ([0.0_f64; HEAD], [0.0_f64; HEAD]);
                for (token, score) in scores.iter().enumerate() {
                    let weight = (score - highest).exp() / total;
                    for (at, value) in row(&values, token).into_iter().enumerate() {
                        sums[at] += weight * f64::from(value);
                        sizes[at] += weight * f64::from(value).abs();
                    }
                }
                let gate = |at: usize| 1.0 / (1.0 + (-f64::from(gates[at])).exp());
                output.extend(
                    sums.iter()
                        .enumerate()
                        .map(|(at, sum)| (sum * gate(at)) as f32),
                );
                bounds.extend(
                    sizes
                        .iter()
                        .enumerate()
                        .map(|(at, size)| (size * gate(at) * share) as f32),
                );
            }
            (output, bounds)
        }

        fn compare_stored(&self, cache: &Cache, text: &[u64], report: &mut Report) {
            // SAFETY: every command has ended.
            let found = unsafe { cache.read(BLOCK, text.len()).unwrap() };
            let [keys, values, block_keys] = self.stored(text);
            report.compare("keys", 0.0, &keys, &found.keys);
            report.compare("values", 0.0, &values, &found.values);
            report.compare("index keys", 0.0, &block_keys, &found.block_keys);
        }
    }

    const TREE: [Option<usize>; 9] = [
        None,
        Some(0),
        Some(0),
        Some(1),
        Some(2),
        Some(2),
        None,
        Some(6),
        Some(4),
    ];

    fn agrees_with_the_scalar_form(macros: &[(&str, i64)], heads: usize) -> Report {
        let bench = Bench::new(macros).always(Form::Registers { heads });
        let mut report = Report::default();
        let mut cache = Cache::new(&bench.device).unwrap();
        let mut text: Vec<u64> = Vec::new();
        let mut next = 0;
        // Rows of 1 to 16, with the kept path at the end, inside and off the first row.
        let passes: [(&[Option<usize>], usize); 5] = [
            (&[None], 0),
            (&TREE, 5),
            (&[None, None, Some(1), Some(2)], 3),
            (&TREE, 8),
            (&[None, Some(0)], 0),
        ];
        for (parents, last) in passes {
            let rows = Rows::new(text.len() as u32, parents);
            let read: Vec<_> = (next..next + parents.len() as u64).collect();
            next += parents.len() as u64;
            let output = bench.pass(&mut cache, &rows, &read, last, true);
            for (row, output) in output.as_chunks::<OUTPUT_WIDTH>().0.iter().enumerate() {
                let path: Vec<_> = text
                    .iter()
                    .copied()
                    .chain(rows.path(row).iter().map(|&row| read[row]))
                    .collect();
                report.compare(
                    format!("{} rows, row {row}", parents.len()),
                    1e-5,
                    &bench.attended(&path),
                    output,
                );
            }
            text.extend(rows.path(last).iter().map(|&row| read[row]));
        }
        bench.compare_stored(&cache, &text, &mut report);
        report
    }

    #[test]
    fn stored_codes_and_outputs_equal_the_scalar_form() {
        for (macros, heads) in [
            (&[][..], 1),
            (&[], 2),
            (&[("SIMDS", 16)], 1),
            (&[("SIMDS", 8)], 2),
        ] {
            let report = agrees_with_the_scalar_form(macros, heads);
            assert!(report.passed(), "{macros:?}, {heads} heads\n{report}");
        }
        assert!(!agrees_with_the_scalar_form(&[("ZEROS", 1)], 1).passed());
    }

    #[test]
    fn the_supported_gpu_runs_the_largest_group() {
        let bench = Bench::new(&[]);
        if bench.device.name() == HARDWARE {
            assert_eq!(bench.kernels.simds(), 32);
        }
    }

    #[test]
    fn a_row_of_a_tree_has_the_bits_of_plain_steps() {
        let bench = Bench::new(&[]).always(Form::Registers { heads: 1 });
        let pairs = Bench::new(&[]).always(Form::Registers { heads: 2 });
        // The rows cross a page of 32 tokens, and the last page of all.
        for start in [30, 2045] {
            let mut cache = Cache::new(&bench.device).unwrap();
            bench.fill(&mut cache, 0..start);
            let read: Vec<_> = (5000..5009).collect();
            let rows = Rows::new(start as u32, &TREE);
            let tree = pairs.pass(&mut cache, &rows, &read, 8, true);
            for row in [3, 5, 7, 8] {
                let mut plain = Cache::new(&bench.device).unwrap();
                bench.fill(&mut plain, 0..start);
                let mut output = Vec::new();
                for (depth, &row) in rows.path(row).iter().enumerate() {
                    output = bench.pass(
                        &mut plain,
                        &Rows::chain((start as usize + depth) as u32, 1),
                        &read[row..=row],
                        0,
                        true,
                    );
                }
                assert!(
                    output == tree[row * OUTPUT_WIDTH..][..OUTPUT_WIDTH],
                    "row {row} after {start} tokens"
                );
            }
        }
    }

    /// Parts of the history in the matrix units, and tokens before the rows.
    const UNITS: [(usize, u64); 9] = [
        (1, 1),
        (1, 30),
        (1, 255),
        (2, 256),
        (4, 700),
        (8, 2040),
        (8, 100),
        (2, 1500),
        (1, 2042),
    ];

    /// Rows of trees and chains in the matrix units, after histories that end inside
    /// a page and cover from one turn of eight pages to all.
    #[test]
    fn matrix_units_agree_with_the_scalar_form() {
        for (parts, start) in UNITS {
            let bench = Bench::new(&[]);
            if bench.device.name() != HARDWARE {
                return;
            }
            let bench = bench.always(Form::Units { parts });
            let mut cache = Cache::new(&bench.device).unwrap();
            bench.fill(&mut cache, 0..start);
            let (mut text, mut report): (Vec<_>, _) = ((0..start).collect(), Report::default());
            let sixteen: Vec<_> = (0..ROWS)
                .map(|row| (row / 2).checked_sub(1).map(|depth| 2 * depth + 1))
                .collect();
            // No row sees more than the longest history that is attended whole.
            for (parents, last) in [
                (&[None][..], 0),
                (&TREE[..2], 0),
                (&TREE[..5], 4),
                (&TREE[..8], 7),
                (&sixteen, 0),
            ] {
                let rows = Rows::new(text.len() as u32, parents);
                if rows.longest() > ATTENDED || parts * rows.count() > 64 {
                    continue;
                }
                let read: Vec<_> = (5000..5000 + parents.len() as u64).collect();
                let output = bench.pass(&mut cache, &rows, &read, last, true);
                for (row, output) in output.as_chunks::<OUTPUT_WIDTH>().0.iter().enumerate() {
                    let path: Vec<_> = text
                        .iter()
                        .copied()
                        .chain(rows.path(row).iter().map(|&row| read[row]))
                        .collect();
                    let (expected, bounds) = bench.attended_within(&path);
                    report.compare_bounded(
                        format!("{} rows, row {row}", rows.count()),
                        5e-3,
                        &expected,
                        output,
                        &bounds,
                    );
                }
                text.extend(rows.path(last).iter().map(|&row| read[row]));
            }
            assert!(
                report.passed(),
                "{parts} parts after {start} tokens\n{report}"
            );
        }
    }

    /// Passes whose size changes, each in the form that the module chooses for it.
    #[test]
    fn chosen_forms_follow_each_other() {
        let bench = Bench::new(&[]);
        let mut cache = Cache::new(&bench.device).unwrap();
        bench.fill(&mut cache, 0..500);
        let (mut text, mut report): (Vec<_>, _) = ((0..500).collect(), Report::default());
        for parents in [
            &[None][..],
            &TREE[..2],
            &TREE,
            &TREE[..5],
            &TREE[..2],
            &[None],
        ] {
            let rows = Rows::new(text.len() as u32, parents);
            let read: Vec<_> = (0..parents.len())
                .map(|row| 6000 + (text.len() + row) as u64)
                .collect();
            let last = parents.len() - 1;
            let output = bench.pass(&mut cache, &rows, &read, last, true);
            text.extend(rows.path(last).iter().map(|&row| read[row]));
            let (expected, bounds) = bench.attended_within(&text);
            report.compare_bounded(
                format!("{} rows", parents.len()),
                5e-3,
                &expected,
                &output[last * OUTPUT_WIDTH..],
                &bounds,
            );
        }
        bench.compare_stored(&cache, &text, &mut report);
        assert!(report.passed(), "{report}");
    }

    #[test]
    fn rows_stored_in_bf16_are_the_rounded_rows() {
        let read: Vec<_> = (5000..5009).collect();
        let forms = [
            Form::Registers { heads: 1 },
            Form::Registers { heads: 2 },
            Form::Units { parts: 1 },
            Form::Units { parts: 2 },
        ];
        for form in forms {
            if matches!(form, Form::Units { .. }) && Device::open().unwrap().name() != HARDWARE {
                continue;
            }
            let [exact, stored] = [&[][..], &[("ROUNDED", 1)]].map(|macros| {
                let bench = Bench::new(macros).always(form);
                let mut cache = Cache::new(&bench.device).unwrap();
                bench.fill(&mut cache, 0..40);
                bench.pass(&mut cache, &Rows::new(40, &TREE), &read, 8, true)
            });
            assert!(
                exact
                    .into_iter()
                    .map(|value| from_bf16(to_bf16(value)))
                    .eq(stored),
                "{form:?}"
            );
        }
    }

    #[test]
    fn a_long_history_agrees() {
        let bench = Bench::new(&[]).always(Form::Registers { heads: 1 });
        let mut cache = Cache::new(&bench.device).unwrap();
        bench.fill(&mut cache, 0..2047);
        let output = bench.pass(
            &mut cache,
            &Rows::chain(2047, 4),
            &[2047, 2048, 2049, 2050],
            3,
            true,
        );
        let text: Vec<_> = (0..2051).collect();
        let mut report = Report::default();
        report.compare(
            "the last token",
            1e-5,
            &bench.attended(&text),
            &output[3 * OUTPUT_WIDTH..],
        );
        assert!(report.passed(), "{report}");
    }

    #[test]
    fn rows_move_across_two_extents() {
        let bench = Bench::new(&[]);
        let mut cache = Cache::new(&bench.device).unwrap();
        bench.fill(&mut cache, 0..4090);
        let parents = [
            None,
            None,
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            Some(5),
            Some(6),
            Some(0),
            Some(8),
            Some(7),
            Some(10),
        ];
        let rows = Rows::new(4090, &parents);
        let read: Vec<_> = (6000..6012).collect();
        bench.pass(&mut cache, &rows, &read, 11, false);
        let mut text: Vec<_> = (0..4090)
            .chain(rows.path(11).iter().map(|&row| read[row]))
            .collect();
        bench.fill(&mut cache, text.len() as u64..text.len() as u64 + 3);
        text.extend(text.len() as u64..text.len() as u64 + 3);
        let mut report = Report::default();
        bench.compare_stored(&cache, &text, &mut report);
        assert!(report.passed(), "{report}");
    }

    #[test]
    fn every_block_keeps_its_own_index_keys() {
        let bench = Bench::new(&[]);
        let mut cache = Cache::new(&bench.device).unwrap();
        cache.prepare(&bench.device, &Rows::chain(0, 4)).unwrap();
        for block in 0..BLOCKS {
            // SAFETY: no command uses the cache yet.
            unsafe {
                cache
                    .index_rows(block)
                    .unwrap()
                    .write(0, &[block as f32 + 1.0; 4 * INDEX_WIDTH])
            };
        }
        let mut command = bench.device.command().unwrap();
        bench
            .kernels
            .keep(&mut command, &cache, &Rows::chain(0, 3), 2);
        command.commit().wait().unwrap();
        // The next token completes the block of four from the kept raw keys.
        let values = bench.device.buffer(ROWS * QUERY_WIDTH * 4).unwrap().whole();
        let queries = bench
            .device
            .buffer(ROWS * OUTPUT_WIDTH * 4)
            .unwrap()
            .whole();
        let ones = bench.device.buffer_of(&[1.0_f32; HEAD]).unwrap().whole();
        let rows = Rows::chain(3, 1);
        let mut command = bench.device.command().unwrap();
        for block in 0..BLOCKS {
            let products = Products {
                queries: &values,
                keys: &values,
                values: &values,
            };
            let step = Step {
                cache: &cache,
                block,
                rows: &rows,
                products,
                queries: &queries,
            };
            bench
                .kernels
                .store(&mut command, &step, [&ones; 3])
                .unwrap();
        }
        command.barrier();
        bench.kernels.keep(&mut command, &cache, &rows, 0);
        command.commit().wait().unwrap();
        for block in 0..BLOCKS {
            // SAFETY: every command has ended.
            let found = unsafe { cache.read(block, 4).unwrap() };
            // The mean of equal values has a norm of one.
            assert!(
                found.block_keys.iter().all(|&value| value == 1.0),
                "block {block}: {:?}",
                &found.block_keys[..4]
            );
        }
    }
}
