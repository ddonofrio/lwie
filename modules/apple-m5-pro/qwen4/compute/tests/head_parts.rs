//! The two parts of the head, and the selection over them.

use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::output::parts::{
    scratch_bytes, split, split_through, Norms, HIGH_BYTES, LOW_BYTES, NORMS,
};

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// From -1 to 1.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn value(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1 << 23) as f32 - 1.0
    }
}

/// Q6_K rows with random codes, multipliers and scales. Each fourth token repeats
/// one from before, so that scores tie.
fn matrix(random: &mut Random, inputs: usize, tokens: usize) -> Vec<u8> {
    let row = inputs / 256 * 210;
    let mut matrix = vec![0; tokens * row];
    for token in 0..tokens {
        if token % 4 == 3 {
            let from = random.next() as usize % token;
            matrix.copy_within(from * row..(from + 1) * row, token * row);
            continue;
        }
        for block in matrix[token * row..][..row].as_chunks_mut::<210>().0 {
            block
                .iter_mut()
                .for_each(|byte| *byte = (random.next() >> 20) as u8);
            // From 2^-11 to 2^-10.
            block[208..].copy_from_slice(&(0x1000 + (random.next() as u16 & 0x3ff)).to_le_bytes());
        }
    }
    matrix
}

/// The scale of a block.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn code_unit(block: &[u8]) -> f32 {
    half(u16::from_le_bytes([block[208], block[209]])) as f32
}

fn half(bits: u16) -> f64 {
    if bits == 0x7C00 {
        f64::INFINITY
    } else {
        f64::from(1024 + (bits & 1023)) * 2_f64.powi(i32::from(bits >> 10) - 25)
    }
}

#[test]
fn both_parts_hold_every_weight_and_the_norms_cover_the_second() {
    let mut random = Random(5);
    // The third has more tokens than two threads split at a time.
    for (inputs, tokens) in [(256, 32), (2048, 77), (256, 2100), (512, 4)] {
        let stored = matrix(&mut random, inputs, tokens);
        let mut weights = vec![0.0; inputs * tokens];
        Format::Q6_K.decode(&stored, &mut weights).unwrap();
        let [parts, other] = [2, 1].map(|threads| {
            let mut parts = stored.clone();
            split(&mut parts, inputs, threads).unwrap();
            parts
        });
        assert!(parts == other);
        let norms = Norms::new(&parts, inputs, 3).unwrap();
        assert_eq!(norms, Norms::new(&parts, inputs, 1).unwrap());
        let (high, low) = parts.split_at(tokens * inputs / 256 * HIGH_BYTES);
        assert_eq!(low.len(), tokens * inputs / 256 * LOW_BYTES);
        for token in 0..tokens {
            let (tile, lane) = (token / 32, token % 32);
            let lanes = (tokens - tile * 32).min(32);
            for block in 0..inputs / 256 {
                let high =
                    &high[(tile * 32 * (inputs / 256) + block * lanes) * 146..][..lanes * 146];
                let scale = half(u16::from_le_bytes(
                    high[lanes * 144 + lane * 2..][..2].try_into().unwrap(),
                ));
                let mut square = 0.0;
                for input in 0..256 {
                    let (run, at) = (input / 64, input % 64);
                    let four = high[(run * lanes + lane) * 32 + at % 32] >> (at / 32 * 4) & 15;
                    let low = low
                        [((token * inputs + block * 256) / 64 + run) * 16 + at / 16 * 4 + at % 4];
                    let two = low >> (at % 16 / 4 * 2) & 3;
                    let factor =
                        scale * f64::from(high[lanes * 128 + lane * 16 + input / 16] as i8);
                    let (estimate, rest) = (
                        factor * (f64::from(four) * 4.0 - 30.5),
                        factor * (f64::from(two) - 1.5),
                    );
                    assert_eq!(
                        estimate + rest,
                        f64::from(weights[token * inputs + block * 256 + input])
                    );
                    square += rest * rest;
                }
                let (norm, largest) = (
                    half(norms.tokens[token * NORMS + block]),
                    half(norms.blocks[tile * NORMS + block]),
                );
                assert!(
                    norm >= square.sqrt()
                        && norm <= square.sqrt() * 1.001 + 6.2e-5
                        && largest >= norm
                );
            }
        }
    }
}

#[test]
fn a_matrix_of_another_size_has_no_parts() {
    for (bytes, inputs) in [
        (0, 256),
        (210, 0),
        (210, 128),
        (211, 256),
        (210 * 9, 256 * 9),
    ] {
        assert!(split(&mut vec![0; bytes], inputs, 1).is_err());
        assert!(Norms::new(&vec![0; bytes], inputs, 1).is_err());
    }
    let mut matrix = vec![0; 210 * 40];
    let bytes = scratch_bytes(&matrix, 256, 2).unwrap();
    assert!(split_through(&mut matrix, 256, 2, &mut vec![0; bytes - 1]).is_err());
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{code_unit, matrix, Random};
    use lwie_qwen4_metal::decode::Format;
    use lwie_qwen4_metal::dense_product::{
        arrange::arrange, Bits, Choice, Decode, Kernel, Rows, Shape,
    };
    use lwie_qwen4_metal::metal::{ByteOrder, Device, View, HARDWARE};
    use lwie_qwen4_metal::output::penalties::{History, Penalties, Stored};
    use lwie_qwen4_metal::output::{
        best_of, parts::split, Candidate, Head, Scored, Selection, MOST_KEPT, MOST_SKIPPING,
        WHOLE_ERROR,
    };

    const INPUTS: usize = 2048;
    /// A multiple of four and more than the inputs.
    const STRIDE: usize = INPUTS + 4;
    const MOST: usize = 16;

    /// The BF16 value below, as f32, which both kinds of rows then hold.
    fn short(value: f32) -> f32 {
        f32::from_bits(value.to_bits() & 0xFFFF_0000)
    }

    /// Rows that lean towards one token each, as those of a model do. The second has
    /// no lean, and its scores are close. The third is what the low bits of one token
    /// leave out, so that nearly its whole score comes from them and reaches the bound.
    /// The squares of the fourth are zero in f32, and those of the fifth infinite.
    fn rows(random: &mut Random, matrix: &[u8], weights: &[f32], outputs: usize) -> Vec<f32> {
        let mut rows: Vec<f32> = (0..MOST)
            .flat_map(|row| {
                let token = random.next() as usize % outputs;
                let lean = if row == 1 { 0.0 } else { 40.0 };
                let own: Vec<_> = weights[token * INPUTS..][..INPUTS]
                    .iter()
                    .map(|weight| short(weight * lean + random.value()))
                    .collect();
                own.into_iter().chain([f32::NAN; 4])
            })
            .collect();
        let hard = 4 * 77;
        for input in 0..INPUTS {
            let block = &matrix[(hard * INPUTS + input) / 256 * 210..][..210];
            let factor = f32::from(block[192 + input % 256 / 16] as i8);
            let code = weights[hard * INPUTS + input] / factor / code_unit(block);
            rows[2 * STRIDE + input] = if factor == 0.0 {
                0.0
            } else {
                ((code.round() as i32 + 32) % 4) as f32 * factor - 1.5 * factor
            };
        }
        for (row, power) in [(3, -100), (4, 80)] {
            rows[row * STRIDE..][..INPUTS]
                .iter_mut()
                .for_each(|value| *value *= 2_f32.powi(power));
        }
        rows
    }

    #[test]
    fn skipping_changes_no_bit_of_the_selection() {
        let device = Device::open().unwrap();
        let mut random = Random(11);
        // The last tile has fewer than 32 tokens.
        let outputs = 2068;
        let shape = Shape {
            format: Format::Q6_K,
            inputs: INPUTS,
            outputs,
        };
        let mut matrix = matrix(&mut random, INPUTS, outputs);
        let mut weights = vec![0.0; INPUTS * outputs];
        shape.format.decode(&matrix, &mut weights).unwrap();
        let hidden = rows(&mut random, &matrix, &weights, outputs);
        let exact: Vec<Vec<f64>> = hidden
            .chunks(STRIDE)
            .map(|row| {
                weights
                    .chunks(INPUTS)
                    .map(|weights| {
                        weights
                            .iter()
                            .zip(row)
                            .map(|(a, b)| f64::from(*a) * f64::from(*b))
                            .sum()
                    })
                    .collect()
            })
            .collect();
        let halves: Vec<u16> = hidden
            .iter()
            .map(|value| (value.to_bits() >> 16) as u16)
            .collect();
        let inputs = [
            device.buffer_of(&hidden).unwrap().whole(),
            device.buffer_of(&halves).unwrap().whole(),
        ];
        let blocks = outputs.div_ceil(32);
        let mut words: Vec<u32> = (0..MOST * blocks).map(|_| random.next() as u32).collect();
        // The first row admits three tokens.
        words[..blocks].fill(0);
        words[2] = 0b10110;
        let mask = device.buffer_of(&words).unwrap().whole();
        split(&mut matrix, INPUTS, 4).unwrap();
        let matrix = device.buffer_of(&matrix).unwrap().whole();

        let units = device.name() == HARDWARE;
        for (alike, rounded) in [(false, false), (false, true), (true, false)] {
            if rounded && !units {
                continue;
            }
            // SAFETY: no command uses the matrix yet.
            let head = unsafe { Head::new(&device, &matrix, shape, MOST, alike).unwrap() };
            let input = Rows {
                view: &inputs[usize::from(rounded)],
                stride: STRIDE,
            };
            let run =
                |rows, admitted: Option<&View>, keep, scored| -> Vec<(Vec<Candidate>, Vec<f32>)> {
                    let best = device.buffer(Selection::bytes(keep, rows)).unwrap().whole();
                    let mut command = device.command().unwrap();
                    head.encode(
                        &mut command,
                        input,
                        rounded,
                        admitted,
                        keep,
                        &best,
                        rows,
                        scored,
                    );
                    command.commit().wait().unwrap();
                    // SAFETY: the only command that uses either has ended.
                    (0..rows)
                        .map(|row| unsafe { (Selection::read(&best, keep, row), head.scores(row)) })
                        .collect()
                };
            let mut one = Vec::new();
            for rows in [1, 2, 3, 8, 16] {
                let mut skipped = 0;
                for admitted in [None, Some(&mask)] {
                    for keep in [1, 20, 64, MOST_KEPT] {
                        let name =
                            format!("alike {alike}, rounded {rounded}, {rows} rows, keep {keep}");
                        let (all, some) = (
                            run(rows, admitted, keep, Scored::All),
                            run(rows, admitted, keep, Scored::Reachable),
                        );
                        for (row, (all, some)) in all.iter().zip(&some).enumerate() {
                            let own = admitted.map(|_| &words[row * blocks..][..blocks]);
                            assert_eq!(all.0, best_of(&all.1, own, keep), "{name}, row {row}");
                            assert_eq!(some.0, all.0, "{name}, row {row}");
                            skipped += all
                                .1
                                .iter()
                                .zip(&some.1)
                                .filter(|(all, some)| all.to_bits() != some.to_bits())
                                .count();
                            let size = (exact[row].iter().map(|score| score * score).sum::<f64>()
                                / outputs as f64)
                                .sqrt();
                            let limit = size
                                * if !alike && rows > 2 && units {
                                    5e-2
                                } else {
                                    1e-5
                                };
                            for (token, &score) in all.1.iter().enumerate().filter(|(token, _)| {
                                own.is_none_or(|own| own[token / 32] >> (token % 32) & 1 == 1)
                            }) {
                                let exact = exact[row][token];
                                assert!(
                                    (exact - f64::from(score)).abs() < limit,
                                    "{name}, row {row}, token {token}: {score} for {exact}"
                                );
                            }
                        }
                        // One kernel and one formula, so the rows beside it change no bit.
                        if alike && keep == 20 && admitted.is_none() {
                            one.push(all[0].clone());
                        }
                    }
                }
                assert_eq!(
                    skipped > 0,
                    rows <= MOST_SKIPPING || alike,
                    "{rows} rows skipped {skipped} tokens"
                );
            }
            assert!(one.iter().all(|own| *own == one[0]));
        }
    }

    /// A penalty can lift a token that a bound on the scores before it leaves out, and a
    /// request without a limit reads every score.
    #[test]
    fn a_request_that_needs_every_score_gets_them() {
        let device = Device::open().unwrap();
        let mut random = Random(13);
        let (outputs, count, keep) = (2068, 3, 20);
        let shape = Shape {
            format: Format::Q6_K,
            inputs: INPUTS,
            outputs,
        };
        let mut matrix = matrix(&mut random, INPUTS, outputs);
        let mut weights = vec![0.0; INPUTS * outputs];
        shape.format.decode(&matrix, &mut weights).unwrap();
        // The plain rows, without the last ones, whose scores leave the range of f32.
        let hidden = rows(&mut random, &matrix, &weights, outputs);
        split(&mut matrix, INPUTS, 4).unwrap();
        let [matrix, halves] = [device.buffer_of(&matrix).unwrap().whole(), {
            let halves: Vec<u16> = hidden
                .iter()
                .map(|value| (value.to_bits() >> 16) as u16)
                .collect();
            device.buffer_of(&halves).unwrap().whole()
        }];
        let hidden = device.buffer_of(&hidden).unwrap().whole();
        let best = device
            .buffer(Selection::bytes(keep, count))
            .unwrap()
            .whole();
        // SAFETY: no command uses the matrix yet.
        let head = unsafe { Head::new(&device, &matrix, shape, MOST, false).unwrap() };
        for rounded in [false, true] {
            if rounded && device.name() != HARDWARE {
                continue;
            }
            let input = Rows {
                view: if rounded { &halves } else { &hidden },
                stride: STRIDE,
            };
            let run = |penalties: Option<&Stored>,
                       temperature: Option<f32>|
             -> Vec<(Vec<Candidate>, Vec<f32>, f32)> {
                let mut command = device.command().unwrap();
                head.encode_all(
                    &mut command,
                    input,
                    rounded,
                    penalties,
                    temperature,
                    keep,
                    &best,
                    count,
                );
                command.commit().wait().unwrap();
                // SAFETY: the only command that uses them has ended.
                (0..count)
                    .map(|row| unsafe {
                        (
                            Selection::read(&best, keep, row),
                            head.scores(row),
                            head.whole(row),
                        )
                    })
                    .collect()
            };
            // Wide enough that the sum does not come from the best token alone.
            let temperature = 50.0;
            let plain = run(None, Some(temperature));
            for (row, (best, scores, whole)) in plain.iter().enumerate() {
                assert_eq!(*best, best_of(scores, None, keep), "row {row}");
                let sum: f64 = scores
                    .iter()
                    .map(|score| {
                        ((f64::from(*score) - f64::from(best[0].score)) / f64::from(temperature))
                            .exp()
                    })
                    .sum();
                assert!(
                    (f64::from(*whole) / sum - 1.0).abs() < WHOLE_ERROR,
                    "row {row}: {whole} for {sum}"
                );
            }
            // Of the first row, a token in the middle of the order with a positive score.
            let order = best_of(&plain[0].1, None, outputs);
            let lifted = order
                .iter()
                .skip(outputs / 4)
                .find(|one| one.score > 0.0)
                .unwrap()
                .id;
            let penalties = Penalties {
                repetition: 1e-3,
                ..Penalties::NONE
            };
            let mut stored =
                Stored::new(&device, History::new(penalties, &[lifted]), outputs).unwrap();
            // SAFETY: no command runs.
            unsafe { stored.place(vec![Vec::new(); count]) };
            for (row, (best, scores, _)) in run(Some(&stored), None).iter().enumerate() {
                let mut expected = plain[row].1.clone();
                stored.history.penalize(&mut expected, &[]);
                assert_eq!(*best, best_of(scores, None, keep), "row {row}");
                assert!(
                    scores
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| (a - b).abs() <= b.abs() * 1e-6),
                    "row {row}"
                );
                assert!(row > 0 || best[0].id == lifted);
            }
        }
    }

    /// A kernel over both parts has the weights of the arranged matrix, and one over the
    /// high bits those with the low bits at their middle.
    #[test]
    fn the_products_read_the_parts() {
        let device = Device::open().unwrap();
        let units = device.name() == HARDWARE;
        let mut random = Random(7);
        // The last tile is not whole, which a late decoding does not take, and then is.
        for outputs in [68, 96] {
            let shape = Shape {
                format: Format::Q6_K,
                inputs: INPUTS,
                outputs,
            };
            let stored = matrix(&mut random, INPUTS, shape.outputs);
            let hidden: Vec<f32> = (0..MOST * STRIDE).map(|_| short(random.value())).collect();
            let (mut tiles, mut parts) = (stored.clone(), stored);
            arrange(shape.format, INPUTS, &mut tiles, 2).unwrap();
            split(&mut parts, INPUTS, 2).unwrap();
            // The mean of the codes with their low bits at 1 and at 2.
            let low_start = shape.outputs * INPUTS / 256 * 146;
            let [mut ones, mut twos] = [parts.clone(), parts.clone()];
            ones[low_start..].fill(0x55);
            twos[low_start..].fill(0xAA);
            let [tiles, parts, ones, twos] =
                [tiles, parts, ones, twos].map(|bytes| device.buffer_of(&bytes).unwrap().whole());
            let halves: Vec<u16> = hidden
                .iter()
                .map(|value| (value.to_bits() >> 16) as u16)
                .collect();
            let inputs = [
                device.buffer_of(&hidden).unwrap().whole(),
                device.buffer_of(&halves).unwrap().whole(),
            ];
            let output = device.buffer(MOST * shape.outputs * 4).unwrap().whole();
            let lanes = [
                Choice::lanes(4, 4),
                Choice::lanes(8, 8).spread().ahead(1),
                Choice::lanes(4, 16).ahead(2),
                Choice::lanes(4, 4).decode(Decode::Mantissa),
            ];
            let matrix_units = [
                Decode::Centred,
                Decode::Offset,
                Decode::Half,
                Decode::Mantissa,
                Decode::Subnormal,
                Decode::Late,
                Decode::LateHeld,
            ]
            .map(|decode| Choice::units(4, 4).spread().decode(decode));
            let slim = [
                (Decode::Mantissa, true),
                (Decode::Mantissa, false),
                (Decode::Subnormal, true),
            ]
            .map(|(decode, short)| Choice {
                rounded: true,
                direct: true,
                slim: true,
                short,
                ..Choice::units(4, 4).spread().decode(decode)
            });
            let choices = lanes
                .into_iter()
                .chain(matrix_units)
                .chain(slim)
                .filter(|choice| (units || !choice.matrix) && choice.valid(shape));
            for choice in choices.flat_map(|choice| [choice, choice.rounded()]) {
                for rows in [1, 4] {
                    let run = |matrix: &View, choice: Choice| -> Vec<f32> {
                        let kernel = Kernel::new(&device, shape, choice, rows, false).unwrap();
                        let mut command = device.command().unwrap();
                        let input = Rows {
                            view: &inputs[usize::from(choice.rounded)],
                            stride: STRIDE,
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
                        command.commit().wait().unwrap();
                        // SAFETY: the only command that writes it has ended.
                        unsafe { output.read(0, rows * shape.outputs) }
                    };
                    assert_eq!(
                        run(&parts, choice.bits(Bits::Apart)),
                        run(&tiles, choice),
                        "{choice:?}, {rows} rows"
                    );
                    let high = choice.bits(Bits::High);
                    if !high.valid(shape) {
                        continue;
                    }
                    let (found, one, two) = (
                        run(&parts, high),
                        run(&ones, choice.bits(Bits::Apart)),
                        run(&twos, choice.bits(Bits::Apart)),
                    );
                    let size = (one.iter().map(|value| value * value).sum::<f32>()
                        / one.len() as f32)
                        .sqrt();
                    for (at, value) in found.iter().enumerate() {
                        let expected = (one[at] + two[at]) / 2.0;
                        assert!(
                            (value - expected).abs()
                                < size * if choice.matrix { 2e-3 } else { 1e-5 },
                            "{choice:?}, output {at}: {value} for {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_head_in_another_order_is_refused() {
        let device = Device::open().unwrap();
        let shape = Shape {
            format: Format::Q6_K,
            inputs: INPUTS,
            outputs: 32,
        };
        let mut bytes = matrix(&mut Random(5), INPUTS, shape.outputs);
        split(&mut bytes, INPUTS, 1).unwrap();
        let matrix = device.buffer_of(&bytes).unwrap().whole().in_file_order();
        for (order, taken) in [
            (ByteOrder::File, false),
            (ByteOrder::Tiles, false),
            (ByteOrder::Parts, true),
        ] {
            matrix.mark(order);
            // SAFETY: no command uses the matrix.
            assert_eq!(
                unsafe { Head::new(&device, &matrix, shape, 1, false) }.is_ok(),
                taken,
                "{order:?}"
            );
        }
    }

    #[test]
    fn only_a_q6_k_matrix_has_parts() {
        let shape = Shape {
            format: Format::Q6_K,
            inputs: 256,
            outputs: 32,
        };
        for bits in [Bits::Apart, Bits::High] {
            let choice = Choice::lanes(4, 1).bits(bits);
            assert!(
                choice.valid(shape)
                    && !choice.valid(Shape {
                        format: Format::Q8_0,
                        ..shape
                    })
            );
        }
        assert!(!Choice::units(4, 4)
            .decode(Decode::Late)
            .bits(Bits::High)
            .valid(shape));
    }
}
