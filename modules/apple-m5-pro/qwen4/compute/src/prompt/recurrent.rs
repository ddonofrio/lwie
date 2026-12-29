//! The recurrent state over the rows of a prompt chunk on the device, in several forms.
//! `recurrent.metal`, `recurrent_sums.metal` and `recurrent_blocks.metal` explain them.

use super::attention::Ends;
use super::state::{BLOCK, HEAD};
use super::{Forms, RECURRENT_BLOCKS_SOURCE, RECURRENT_SOURCE, RECURRENT_SUMS_SOURCE};
use crate::metal::{Command, Device, Library, Pipeline, View};
use crate::recurrent;
use std::io;
use std::ops::Range;

const FLOAT: usize = size_of::<f32>();
/// Bytes of a value in BF16.
const SHORT: usize = size_of::<u16>();
/// Widths of a row in recurrent.metal: the queries or keys, the values, and the factors.
const KEYS: usize = 2048;
const VALUES: usize = 4096;
const FACTORS: usize = KEY_HEADS + 2 * HEADS;
const HEADS: usize = VALUES / HEAD;
const KEY_HEADS: usize = KEYS / HEAD;
/// Bytes that a threadgroup of `lwie_prompt_copy` copies.
pub const COPIED: usize = 4096;
/// Threads of a threadgroup of `StateForm::Sums`.
const GROUP: usize = 256;
/// Bytes of a block solved for a value head.
const SOLVED_BYTES: usize = 2304;

/// How the recurrent state goes through the rows of a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateForm {
    /// One row after another, with the operations of a plain step.
    Rows,
    /// The same operations and bits, laid out so that a thread reads fewer keys and
    /// queries.
    Sums,
    /// The same with two value heads in a SIMD group, those that share their keys.
    Pairs,
    /// In blocks of 16 rows in the matrix units, with keys and queries as two FP16
    /// parts. The state differs from that of `Rows` by rounding.
    Blocks,
    /// The same blocks with keys, queries, values and what the rows read in BF16, over
    /// products in BF16.
    Rounded,
    /// `Blocks` with two kernels in place of four, so that neither the values nor what
    /// the rows read go through memory.
    Joined,
}

impl StateForm {
    pub const ALL: [Self; 6] = [
        Self::Rows,
        Self::Sums,
        Self::Pairs,
        Self::Blocks,
        Self::Rounded,
        Self::Joined,
    ];

    /// The first of these forms that the set has.
    pub fn of(forms: Forms) -> Self {
        if forms.has(Forms::STATE_ROUNDED) {
            Self::Rounded
        } else if forms.has(Forms::STATE_BLOCKS) {
            Self::Blocks
        } else if forms.has(Forms::STATE_PAIRS) {
            Self::Pairs
        } else if forms.has(Forms::STATE_JOINED) {
            Self::Joined
        } else if forms.has(Forms::STATE_SUMS) {
            Self::Sums
        } else {
            Self::Rows
        }
    }

    /// Whether `StateRows::projected` holds BF16 values, and not FP32.
    pub fn rounds(self) -> bool {
        self == Self::Rounded
    }

    fn in_blocks(self) -> bool {
        matches!(self, Self::Blocks | Self::Rounded | Self::Joined)
    }
}

/// Choices inside `StateForm::Rounded`, to time them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tuning {
    /// Fast math without other orders of a sum, in place of safe math.
    pub fast: bool,
    /// The first product of a block writes what its rows read, and not zeros before it.
    pub first: bool,
    /// SIMD groups of a threadgroup that scans: 1, 2, 4 or 8.
    pub walk: usize,
    /// Rows after which a scan sets its scales anew. A prompt needs 64.
    pub fresh: usize,
}

impl Tuning {
    pub const USUAL: Self = Self {
        fast: false,
        first: false,
        walk: 2,
        fresh: 64,
    };
}

/// The recurrent state over the rows of a chunk.
pub struct PromptState {
    form: StateForm,
    walk: usize,
    /// `StateForm::Joined` has neither these nor `outputs`.
    inputs: Option<Pipeline>,
    /// Only for the forms in blocks.
    solve: Option<Pipeline>,
    scan: Pipeline,
    outputs: Option<Pipeline>,
    keep: Pipeline,
    /// Copies the state of a block.
    pub copy: Pipeline,
}

/// What the recurrent state of a chunk reads and writes. A chunk has the number of its
/// rows, whether the state is still empty, and where the tape has the three rows before.
#[derive(Clone, Copy)]
pub struct StateRows<'a> {
    pub state: &'a View,
    pub tape: &'a View,
    pub weights: &'a recurrent::Weights,
    /// In the format that `StateForm::rounds` tells.
    pub projected: &'a View,
    pub gates: &'a View,
    /// Views with the bytes of `bytes`, in its order. `StateForm::Joined` leaves `values`
    /// and `factors` alone, and they are small then.
    pub pairs: &'a View,
    pub values: &'a View,
    pub factors: &'a View,
    pub solved: &'a View,
    pub output: &'a View,
}

impl PromptState {
    pub fn new(device: &Device, form: StateForm) -> io::Result<Self> {
        Self::tuned(device, form, Tuning::USUAL)
    }

    /// `tuning` counts for `StateForm::Rounded`.
    pub fn tuned(device: &Device, form: StateForm, tuning: Tuning) -> io::Result<Self> {
        let usual = Self::library(device, StateForm::Rows)?;
        let own = Self::tuned_library(device, form, tuning)?;
        let kernel = |(name, threads)| own.pipeline(name, threads);
        let (scan, others, solve) = match form {
            StateForm::Rows => (
                ("lwie_prompt_recurrent_scan", 512),
                Some([
                    ("lwie_prompt_recurrent_inputs", 32),
                    ("lwie_prompt_recurrent_outputs", 32),
                ]),
                None,
            ),
            StateForm::Sums | StateForm::Pairs => (
                ("lwie_prompt_sums_scan", GROUP),
                Some([
                    ("lwie_prompt_sums_inputs", GROUP),
                    ("lwie_prompt_sums_outputs", GROUP),
                ]),
                None,
            ),
            StateForm::Blocks => (
                ("lwie_prompt_blocks_scan", 256),
                Some([
                    ("lwie_prompt_blocks_inputs", 32),
                    ("lwie_prompt_recurrent_outputs", 32),
                ]),
                Some(("lwie_prompt_blocks_solve", 128)),
            ),
            StateForm::Rounded => (
                ("lwie_prompt_blocks_scan", 32 * tuning.walk),
                Some([
                    ("lwie_prompt_blocks_inputs", GROUP),
                    ("lwie_prompt_blocks_outputs", GROUP),
                ]),
                Some(("lwie_prompt_blocks_solve", 64)),
            ),
            StateForm::Joined => (
                ("lwie_prompt_blocks_scan", 256),
                None,
                Some(("lwie_prompt_joined_solve", 128)),
            ),
        };
        let [inputs, outputs] = match others {
            Some(others) => others.map(|own| kernel(own).map(Some)),
            None => [Ok(None), Ok(None)],
        };
        Ok(Self {
            form,
            walk: tuning.walk,
            inputs: inputs?,
            solve: solve.map(kernel).transpose()?,
            scan: kernel(scan)?,
            outputs: outputs?,
            keep: if form.rounds() {
                own.pipeline("lwie_prompt_blocks_keep", 256)?
            } else {
                usual.pipeline("lwie_prompt_recurrent_keep", 256)?
            },
            copy: usual.pipeline("lwie_prompt_copy", COPIED / 16)?,
        })
    }

    /// Advances the state and gives the output rows, after a barrier. `copies` have the
    /// rows before each copy, ascending, with the places of its state and of its raw
    /// rows. The rows after a copy go on from it as another chunk would.
    #[allow(clippy::too_many_arguments)] // The chunk, its copies and where a stage ends.
    pub fn encode(
        &self,
        command: &mut Command,
        views: &StateRows<'_>,
        chunk: &[u32; 5],
        rows: usize,
        copies: &[(usize, [View; 2])],
        ends: &Ends<'_>,
    ) -> io::Result<()> {
        let mut first = 0;
        // Where the tape has the three tokens before the next row.
        let (mut before, mut last) = (views.tape, [chunk[2], chunk[3], chunk[4]]);
        for (row, [state, raw]) in copies {
            self.part(
                command,
                &StateRows {
                    tape: before,
                    ..*views
                },
                (chunk[1] != 0, last),
                first..*row,
                raw,
                ends,
            )?;
            command.dispatch::<u32>(
                &self.copy,
                &[views.state, state],
                &[],
                state.length() / COPIED,
            );
            if *row == rows {
                command.dispatch::<u32>(&self.copy, &[raw, views.tape], &[], raw.length() / COPIED);
            }
            command.barrier();
            (first, before, last) = (*row, raw, [0, 1, 2]);
        }
        if first < rows {
            self.part(
                command,
                &StateRows {
                    tape: before,
                    ..*views
                },
                (chunk[1] != 0, last),
                first..rows,
                views.tape,
                ends,
            )?;
        }
        Ok(())
    }

    /// Goes through some rows of a chunk, and leaves the raw rows of the last three tokens
    /// in `kept`. `before` says whether the state is empty at the start of the chunk, and
    /// where the tape has the three tokens before the part.
    fn part(
        &self,
        command: &mut Command,
        views: &StateRows<'_>,
        before: (bool, [u32; 3]),
        part: Range<usize>,
        kept: &View,
        ends: &Ends<'_>,
    ) -> io::Result<()> {
        let rows = part.len();
        let from = |view: &View, bytes: usize| view.part(part.start * bytes, rows * bytes);
        let value = if self.form.rounds() { SHORT } else { FLOAT };
        let [projected, gates, output] = [
            from(
                views.projected,
                recurrent::Recurrent::PROJECTED_BYTES / FLOAT * value,
            )?,
            from(views.gates, recurrent::Recurrent::GATE_BYTES)?,
            from(views.output, VALUES * SHORT)?,
        ];
        let views = &StateRows {
            projected: &projected,
            gates: &gates,
            output: &output,
            ..*views
        };
        let (empty, [a, b, c]) = before;
        let chunk = &[rows as u32, u32::from(empty && part.start == 0), a, b, c];
        let StateRows {
            state,
            tape,
            weights,
            projected,
            gates,
            pairs,
            values,
            factors,
            solved,
            output,
        } = *views;
        let products = [
            tape,
            projected,
            gates,
            &weights.convolution,
            &weights.a,
            &weights.bias,
        ];
        let (Some(first), Some(outputs)) = (&self.inputs, &self.outputs) else {
            let solve = self.solve.as_ref().expect("the forms in blocks solve them");
            command.dispatch(
                solve,
                &[&products[..], &[pairs, solved]].concat(),
                chunk,
                rows.div_ceil(BLOCK) * KEY_HEADS,
            );
            command.barrier();
            ends(command, "recurrent step, solve")?;
            let views = [
                state,
                pairs,
                solved,
                projected,
                tape,
                &weights.convolution,
                &weights.norm,
                output,
            ];
            command.dispatch(&self.scan, &views, chunk, HEADS);
            // The scan still reads the tape, which `kept` can be.
            command.barrier();
            command.dispatch(&self.keep, &[tape, projected, kept], chunk, 8);
            command.barrier();
            return ends(command, "recurrent step, scan");
        };
        let mut inputs = |own: &[&View], groups| {
            command.dispatch(first, &[&products[..], own].concat(), chunk, groups);
            command.barrier();
            ends(command, "recurrent step, inputs")
        };
        // Threadgroups of the outputs.
        let mut last = rows * HEADS;
        match self.form {
            StateForm::Rows => {
                let [queries, keys] = Self::halves(pairs, rows)?;
                inputs(&[&queries, &keys, values, factors], rows * KEY_HEADS)?;
                command.dispatch(
                    &self.scan,
                    &[state, &queries, &keys, values, factors],
                    chunk,
                    HEADS,
                );
            }
            StateForm::Sums | StateForm::Pairs => {
                // Eight parts to a threadgroup. A part is one key head of 16 rows, eight
                // rows of a state, and one value head of eight rows.
                inputs(&[pairs, values, factors], rows.div_ceil(16) * KEY_HEADS / 8)?;
                let heads = if self.form == StateForm::Sums {
                    HEADS
                } else {
                    KEY_HEADS
                };
                command.dispatch(
                    &self.scan,
                    &[state, pairs, values, factors],
                    chunk,
                    heads * 16 / 8,
                );
                last = rows.div_ceil(8) * HEADS / 8;
            }
            StateForm::Blocks | StateForm::Rounded | StateForm::Joined => {
                let blocks = rows.div_ceil(BLOCK);
                // The rounded form puts eight SIMD groups in a threadgroup of the inputs and
                // of the outputs, and `Tuning::walk` in one of the scan.
                let (crowd, scanning) = if self.form.rounds() {
                    (8, self.walk)
                } else {
                    (1, 8)
                };
                last = rows * HEADS / crowd;
                inputs(
                    &[pairs, values, factors],
                    blocks * BLOCK * KEY_HEADS / crowd,
                )?;
                let solve = self.solve.as_ref().expect("the forms in blocks solve them");
                command.dispatch(solve, &[pairs, factors, solved], chunk, blocks * KEY_HEADS);
                command.barrier();
                ends(command, "recurrent step, solve")?;
                command.dispatch(
                    &self.scan,
                    &[state, pairs, solved, values],
                    chunk,
                    HEADS * (HEAD / BLOCK) / scanning,
                );
            }
        }
        command.dispatch(&self.keep, &[tape, projected, kept], chunk, 8);
        command.barrier();
        ends(command, "recurrent step, scan")?;
        command.dispatch(
            outputs,
            &[values, projected, &weights.norm, output],
            chunk,
            last,
        );
        command.barrier();
        ends(command, "recurrent step, outputs")
    }

    /// The queries and the keys of `rows` rows for the form row by row.
    fn halves(pairs: &View, rows: usize) -> io::Result<[View; 2]> {
        let bytes = rows * KEYS * FLOAT;
        Ok([pairs.part(0, bytes)?, pairs.part(bytes, bytes)?])
    }

    /// Bytes of the queries with the keys, the values, the factors and the solved blocks
    /// of `rows` rows.
    pub fn bytes(form: StateForm, rows: usize) -> [usize; 4] {
        let solved = if form.in_blocks() {
            rows.div_ceil(BLOCK) * HEADS * SOLVED_BYTES
        } else {
            0
        };
        let value = if form.rounds() { SHORT } else { FLOAT };
        if form == StateForm::Joined {
            // Its kernels take neither values nor factors, and a view cannot be empty.
            return [
                rows.next_multiple_of(BLOCK) * 2 * KEYS * FLOAT,
                rows * FLOAT,
                rows * FLOAT,
                solved,
            ];
        }
        [
            rows.next_multiple_of(BLOCK) * 2 * KEYS * value,
            rows * VALUES * value,
            rows * FACTORS * FLOAT,
            solved,
        ]
    }

    /// The kernels of a form. Those of `StateForm::Rows` are in each of them.
    pub fn library(device: &Device, form: StateForm) -> io::Result<Library> {
        Self::tuned_library(device, form, Tuning::USUAL)
    }

    fn tuned_library(device: &Device, form: StateForm, tuning: Tuning) -> io::Result<Library> {
        let own = match form {
            StateForm::Rows => "",
            StateForm::Sums | StateForm::Pairs => RECURRENT_SUMS_SOURCE,
            StateForm::Blocks | StateForm::Rounded | StateForm::Joined => RECURRENT_BLOCKS_SOURCE,
        };
        let source = [recurrent::SOURCE, RECURRENT_SOURCE, own].join("\n");
        let macros = [
            ("ROWS", 8),
            ("SIMD_GROUPS", 16),
            ("PAIRED", (form == StateForm::Pairs).into()),
            ("SHORT", form.rounds().into()),
            ("JOINED", (form == StateForm::Joined).into()),
            ("WALK", tuning.walk as i64),
            ("FIRST", tuning.first.into()),
            ("FRESH_ROWS", tuning.fresh as i64),
        ];
        if form.rounds() && tuning.fast {
            // The two parts of an operand and what the decays round off need the written order.
            device.library(
                &format!("#pragma clang fp reassociate(off)\n{source}"),
                &macros,
            )
        } else {
            device.safe_library(&source, &macros)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::state::{distance, exact, Rows};
    use super::*;
    use crate::decode::{from_bf16, to_bf16};
    use crate::metal::HARDWARE;
    use crate::recurrent::Recurrent;

    const PROJECTED: usize = Recurrent::PROJECTED_BYTES / FLOAT;

    fn noise(seed: usize, count: usize) -> Vec<f32> {
        let mut state = (seed as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// The state after chunks of several lengths, and what every row read of it, against
    /// the recurrence in f64 from the same keys, queries, values and gates.
    #[test]
    fn every_form_of_the_state_is_as_near_to_f64_as_row_by_row() {
        const CHUNKS: &[usize] = &[130, 64, 16, 1, 5];
        let device = Device::open().unwrap();
        if device.name() != HARDWARE {
            println!("{} has no matrix units, so no prompt pass", device.name());
            return;
        }
        let rows: usize = CHUNKS.iter().sum();
        // Neighbours are alike, so that a key reads much of what the ones before it wrote.
        let mut projected = noise(0, rows * PROJECTED);
        projected[..PROJECTED]
            .iter_mut()
            .for_each(|value| *value = from_bf16(to_bf16(*value)));
        for at in PROJECTED..projected.len() {
            // `Rounded` takes BF16, so all of them get values that it holds.
            projected[at] = from_bf16(to_bf16(
                0.8 * projected[at - PROJECTED] + 0.6 * projected[at],
            ));
        }
        let gates: Vec<f32> = noise(1, rows * 2 * HEADS)
            .iter()
            .map(|gate| 2.0 * gate)
            .collect();
        let made = |values: Vec<f32>| device.buffer_of(&values).unwrap().whole();
        let near = |token: usize, count: usize, base: f32, scale: f32| {
            made(
                noise(token, count)
                    .iter()
                    .map(|value| base + scale * value)
                    .collect(),
            )
        };
        let weights = recurrent::Weights {
            // From decays near one to fast ones.
            convolution: near(2, 4 * (2 * KEYS + VALUES), 0.2, 0.5),
            a: near(3, HEADS, -0.5, 0.4),
            bias: near(4, HEADS, -4.0, 4.0),
            norm: near(5, HEAD, 1.0, 0.25),
        };
        let view = |bytes: usize| device.buffer(bytes).unwrap().whole();

        let run_in = |form: StateForm, chunks: &[usize]| {
            let kernels = PromptState::new(&device, form).unwrap();
            let usual = PromptState::new(&device, StateForm::Rows).unwrap();
            let (state, tape) = (view(Recurrent::STATE_BYTES), view(32 * 2 * VALUES * FLOAT));
            let (mut first, mut lines, mut outputs) = (0, Vec::new(), Vec::new());
            let mut read = [const { Vec::<f32>::new() }; 4];
            for &count in chunks {
                let padded = count.next_multiple_of(64);
                let [pairs, own_pairs] = [(); 2].map(|()| view(2 * padded * KEYS * FLOAT));
                // Memory may hold anything, so a block that is short has to say so.
                // SAFETY: no command uses the new memory.
                unsafe { pairs.write(0, &vec![f32::NAN; 2 * padded * KEYS]) };
                let [values, own_values] = [(); 2].map(|()| view(padded * VALUES * FLOAT));
                let [factors, own_factors] = [(); 2].map(|()| view(padded * FACTORS * FLOAT));
                let (solved, output) = (
                    view(PromptState::bytes(StateForm::Blocks, padded)[3]),
                    view(padded * VALUES * SHORT),
                );
                let own_rows = &projected[first * PROJECTED..][..count * PROJECTED];
                let inputs = made(own_rows.to_vec());
                let rounded: Vec<u16> = own_rows.iter().map(|&value| to_bf16(value)).collect();
                let rounded = device.buffer_of(&rounded).unwrap().whole();
                let gates = made(gates[first * 2 * HEADS..][..count * 2 * HEADS].to_vec());
                let last = if first == 0 {
                    [u32::from(u8::MAX); 3]
                } else {
                    [0, 1, 2]
                };
                let chunk = [
                    count as u32,
                    u32::from(first == 0),
                    last[0],
                    last[1],
                    last[2],
                ];
                let [queries, keys] = PromptState::halves(&own_pairs, count).unwrap();
                let mut command = device.command().unwrap();
                command.dispatch(
                    usual.inputs.as_ref().unwrap(),
                    &[
                        &tape,
                        &inputs,
                        &gates,
                        &weights.convolution,
                        &weights.a,
                        &weights.bias,
                        &queries,
                        &keys,
                        &own_values,
                        &own_factors,
                    ],
                    &chunk,
                    count * KEY_HEADS,
                );
                command.barrier();
                kernels
                    .encode(
                        &mut command,
                        &StateRows {
                            state: &state,
                            tape: &tape,
                            weights: &weights,
                            projected: if form.rounds() { &rounded } else { &inputs },
                            gates: &gates,
                            pairs: &pairs,
                            values: &values,
                            factors: &factors,
                            solved: &solved,
                            output: &output,
                        },
                        &chunk,
                        count,
                        &[],
                        &|_, _| Ok(()),
                    )
                    .unwrap();
                command.commit().wait().unwrap();
                // SAFETY: the command has ended.
                unsafe {
                    for (read, (view, width)) in read.iter_mut().zip([
                        (&queries, KEYS),
                        (&keys, KEYS),
                        (&own_values, VALUES),
                        (&own_factors, FACTORS),
                    ]) {
                        read.extend(view.read::<f32>(0, count * width));
                    }
                    if form.rounds() {
                        lines.extend(
                            values
                                .read::<u16>(0, count * VALUES)
                                .into_iter()
                                .map(from_bf16),
                        );
                    } else {
                        lines.extend(values.read::<f32>(0, count * VALUES));
                    }
                    outputs.extend(output.read::<u16>(0, count * VALUES));
                }
                first += count;
            }
            // SAFETY: as above.
            let state = unsafe { state.read::<f32>(0, HEADS * HEAD * HEAD) };
            (state, lines, outputs, read)
        };
        let run = |form| run_in(form, CHUNKS);

        let pick = |all: &[f32], width: usize, from: usize, count: usize| -> Vec<f32> {
            all.chunks(width)
                .flat_map(|row| &row[from..from + count])
                .copied()
                .collect()
        };
        let forms = [
            StateForm::Rows,
            StateForm::Blocks,
            StateForm::Rounded,
            StateForm::Joined,
        ]
        .map(|form| (form, run(form)));
        let mut worst = [[0.0_f64; 2]; 4];
        let mut wrong = [0; 4];
        // SAFETY: every command has ended.
        let norm = unsafe { weights.norm.read::<f32>(0, HEAD) };
        for (((form, (state, lines, outputs, read)), worst), wrong) in
            forms.iter().zip(&mut worst).zip(&mut wrong)
        {
            // `Joined` stores no lines, and its output rows show what they were.
            let stored = *form != StateForm::Joined;
            assert!(
                state.iter().all(|value| value.is_finite())
                    && (!stored || lines.iter().all(|value| value.is_finite()))
            );
            assert!(outputs.len() == rows * VALUES);
            let [queries, keys, values, factors] = read;
            for head in 0..HEADS {
                let key_head = head % KEY_HEADS;
                let [keys, queries] =
                    [keys, queries].map(|all| pick(all, KEYS, key_head * HEAD, HEAD));
                let own = pick(values, VALUES, head * HEAD, HEAD);
                let [decays, betas] = [KEY_HEADS + head, KEY_HEADS + HEADS + head]
                    .map(|at| pick(factors, FACTORS, at, 1));
                let mut expected = vec![0.0; HEAD * HEAD];
                let expected_lines = exact(
                    &Rows {
                        keys: &keys,
                        queries: &queries,
                        values: &own,
                        decays: &decays,
                        betas: &betas,
                    },
                    &mut expected,
                );
                let found = pick(lines, VALUES, head * HEAD, HEAD);
                worst[0] = worst[0].max(distance(
                    &expected,
                    &state[head * HEAD * HEAD..][..HEAD * HEAD],
                ));
                if stored {
                    worst[1] = worst[1].max(distance(&expected_lines, &found));
                }
                for (row, line) in expected_lines.chunks(HEAD).enumerate() {
                    let scale = 1.0
                        / (line.iter().map(|x| x * x / HEAD as f64).sum::<f64>() / HEAD as f64
                            + 1e-6)
                            .sqrt();
                    for (at, x) in line.iter().enumerate() {
                        let place = head * HEAD + at;
                        let gate = 1.0
                            / (1.0
                                + (-f64::from(
                                    projected[row * PROJECTED + 2 * KEYS + VALUES + place],
                                ))
                                .exp());
                        let value = x / (HEAD as f64).sqrt() * scale * f64::from(norm[at]) * gate;
                        *wrong +=
                            usize::from(to_bf16(value as f32) != outputs[row * VALUES + place]);
                    }
                }
            }
            println!("{form:?}: the worst head is {:.1} of 2^-24 off", worst[0]);
            if stored {
                println!("{form:?}: its rows {:.1}", worst[1]);
            }
            println!(
                "{form:?}: {wrong} of {} output values are not the nearest BF16 to those of f64",
                rows * VALUES
            );
        }
        assert!(worst[3][0] <= (2.0 * worst[0][0]).max(24.0));
        assert!(wrong[3] * 100 <= rows * VALUES);
        for at in 0..2 {
            assert!(worst[1][at] <= (2.0 * worst[0][at]).max(24.0));
            // BF16 keeps eight bits: half a unit is 1/512 of a value, 32,768 on this scale.
            assert!(worst[2][at] <= 3.0 * 32_768.0);
        }
        // The other layouts of the same operations leave the same bits.
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        let expected = &forms[0].1;
        for form in [StateForm::Sums, StateForm::Pairs] {
            let found = run(form);
            assert!(
                bits(&found.0) == bits(&expected.0),
                "{form:?} leaves another state"
            );
            assert!(
                bits(&found.1) == bits(&expected.1),
                "{form:?} reads other rows"
            );
            assert!(found.2 == expected.2, "{form:?} gives other output rows");
        }
        // A chunk may end at any multiple of 64 rows, where a prompt goes on from a copy.
        for form in [StateForm::Blocks, StateForm::Rounded, StateForm::Joined] {
            let (whole, parts) = (run_in(form, &[216]), run_in(form, &[128, 64, 24]));
            assert!(
                bits(&whole.0) == bits(&parts.0)
                    && (form == StateForm::Joined || bits(&whole.1) == bits(&parts.1))
                    && whole.2 == parts.2,
                "{form:?} depends on the chunks"
            );
        }
        let near = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(a, b)| a != b).count();
        println!(
            "{} of {} output values have other bits",
            near(&forms[0].1 .2, &forms[1].1 .2),
            rows * VALUES
        );
        assert!(near(&forms[0].1 .2, &forms[1].1 .2) * 100 <= rows * VALUES);
    }
}
