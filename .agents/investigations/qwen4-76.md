# QWEN4-76 · How fast can the recurrent state of a Qwen4 prompt go through its rows?

**Status.** Open · **Stage.** Prototype · **Scope.** Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows · **Opened.** 2026-12-25

## Reason

[Issue #172](https://github.com/ddonofrio/lwie/issues/172). [The split of a prompt by stage](https://github.com/ddonofrio/lwie/issues/54#issuecomment-8062392537) gives the chain of rows 221 ms and the kernels before and after it 51 ms, of the 2,690 ms to the first token at 4,000 tokens. The target is about 70 ms for the three. Splash takes blocks of 16 rows with BF16 keys and queries in the matrix units (`docs/internals.md:667-705` at `4250b866`).

## Explanation

| Field | Record |
| --- | --- |
| Observation | The chain takes 3.7 ms for a chunk of a block. Its sums need about 1 ms at the rate that we estimate for the ALUs |
| Mechanism | A lane has four of the 16 sums of a state row. So it reads 32 values of the key, 32 of the query and the key once more for the update, for 32 state values. A lane that has one sum of four state rows needs eight of each, which stay in registers. Competing explanation: the threads wait for the sums of the row before, and then the layout wins nothing |
| Second form | Two value heads share their keys. With both in a SIMD group the 32 heads take 16 cores once and not twice, and each read serves twice the sums. It needs about 100 registers a thread, which can cost more than it wins |
| Prediction | The chain falls from 221 ms to between 80 and 140 at 4,000 tokens. The inputs and outputs fall too, because a SIMD group reads each row once for the four taps, and threadgroups have 256 threads and not 32 |
| Control | The present kernels in the same process, twice (`best` and `again`) |
| Inputs | `long.txt` of [QWEN4-43](qwen4-43.md), 4,000 and 32,000 tokens |
| Invariants | `state_sums` and `state_pairs` have every operation in the same order, so state, rows and outputs keep their bits. `state_blocks` rounds in other places |
| Falsifier | The whole prompt gains less than the spread between `best` and `again` |
| Decision | The faster of the two forms with the same bits joins `Forms::BEST` if the whole prompt gains at both lengths. `state_blocks` changes a numerical condition, so it stays off unless it is clearly faster than both, and then the fidelity gate decides, as for every other change of rounding |

**The form in blocks.** For 16 rows a kernel first solves how each row depends on the ones before it, from the keys, queries and gates alone. The state then meets the block in three matrix products. The matrix units take no FP32, so each operand enters as two FP16 parts and the product of the two small parts is left out.

## Evidence

- Code: [recurrent_sums.metal](../../modules/apple-m5-pro/qwen4/compute/src/prompt/recurrent_sums.metal), [recurrent_blocks.metal](../../modules/apple-m5-pro/qwen4/compute/src/prompt/recurrent_blocks.metal) and [the switches](../../modules/apple-m5-pro/qwen4/compute/src/prompt/forms.rs) `state_sums`, `state_pairs` and `state_blocks`
- In the emulation of the device, over chunks of 130, 64, 16, 1 and 5 rows of made inputs, `state_sums` and `state_pairs` leave every bit of the state, the rows and the outputs of the present kernels
- Distance from the recurrence in f64, as the root mean square of the error over that of the state, in units of 2^-24. Made inputs on the processor:

| Keys | Present form: 700 rows | 32,768 rows | Blocks, two FP16 parts: 700 rows | 8,192 rows | 32,768 rows | Blocks, BF16 keys as in Splash: 700 rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Near one another, slow decay | 6.4 | 7.5 to 9.5 | 11.4 | 13.1 to 15.8 | 13.2 to 16.7 | 26,972 |
| Unrelated, fast decay | 1.0 | 1.5 | 2.1 | 2.5 | 2.8 | 28,367 |

- Kernels in the emulation, worst of 32 heads after 216 rows: present form 4.3 for the state and 3.7 for the rows, blocks 3.8 and 3.8. 208 of 884,736 output values differ, which are BF16
- Whole prompt pass on the small model in the emulation: `state_sums` and `state_pairs` give the bits of the present kernels in every row. With `state_blocks` the rows differ by 4.7e-3 (limit 2e-2), because the products round their rows to BF16 and any change of a state moves some of them
- The error does not grow with the length of the text, because the decay forgets it
- BF16 keys put the state about 4,000 times further from f64 than two FP16 parts, so the first forms leave them out. `state_rounded`, below, takes them back
- On the M5 Pro all checks pass, and the state is 4.3 units of 2^-24 from f64 with the present form and 4.9 with blocks
- A real prompt of 4,000 tokens, at `4a4eec6b`: `state_sums` and `state_pairs` change no bit of the state or of the last row. With `state_blocks` the state is 1.5e6 of those units from the present one, and with plain steps in place of the prompt pass 3.8e6

**Times on the Mac mini**, first token in ms, two visits:

| Arm | Alone, 4,000 tokens, `cb6930e9` |
| --- | ---: |
| The present form | 2,552.5 |
| `state_sums` | 2,509.0 |
| `state_pairs` | 2,549.8 |
| `state_blocks` | 2,431.5 |

| With the faster forms of the other stages, `611f25b4` | 4,000 tokens | 32,000 tokens |
| --- | ---: | ---: |
| `state_sums` | 1,902 | 16,128 |
| `state_blocks` | 1,845 | 15,567 |

- The three kernels fell from 272 to 227 ms at 4,000 tokens with `state_sums`, and the chain alone from 221 to 177. The prediction was 80 to 140 for the chain, so it does not hold
- The fidelity gate passes with `state_blocks`: 95.90% of first choices and 96.10% of the odds. With `state_sums` they are 95.90% and 96.24%. The largest KL is 4.60 with blocks, at one position of new prose, and 2.10 without them.

| Stage, ms at 4,000 and 32,000 tokens, with the other faster forms | `state_sums` | `state_blocks` |
| --- | ---: | ---: |
| Inputs | 30.6 and 243.3 | 32.5 and 261.9 |
| Solve | | 26.7 and 221.4 |
| Scan | 177.2 and 1,435.7 | 60.1 and 494.4 |
| Outputs | 19.2 and 154.3 | 20.4 and 162.2 |

- **The largest KL is no fault of the blocks.** In a second run, at `d5bed4d7`, the largest one without them is 6.61, at prefix 632 of new prose, where it is 0.44 with them. With them it is 3.46, at prefix 631, where it is 4.21 without. The peaks come with both forms and move, as near ties do

- **A prompt that goes on from a copy of the state.** A form in blocks carried two things past a stop: the scale of the state and what the decays round off. So a prompt cut in another place got other bits. Both forms now set them anew every 64 rows, as a walk that starts there does. In the emulation 216 rows in one chunk leave the bits of chunks of 128, 64 and 24, and without the change they do not. So the walk can stop for a copy at any multiple of 64 tokens. [Issue #94](https://github.com/ddonofrio/lwie/issues/94) needs this

**Splash's kernels beside ours.** [This program](../../modules/apple-m5-pro/qwen4/compute/examples/prompt_state/main.rs) runs the four kernels of Splash's build at `4250b866` over the same made rows, 30 blocks in a chain. Mac mini, `ab0be6e9`, medians of eight rounds in ms for a prompt of 4,096 tokens. A second run differs by 0.4% at most:

| Form | Inputs | Solve | Scan | Outputs | Whole |
| --- | ---: | ---: | ---: | ---: | ---: |
| `state_sums` | 30.4 | | 182.3 | 18.7 | 231.4 |
| `state_blocks` | 32.5 | 26.7 | 61.8 | 20.0 | 141.1 |
| Splash | 17.4 | 11.8 | 39.0 | 11.8 | 79.3 |

- Splash gains in every stage. It keeps products, keys, queries, values and what the rows read in BF16. We keep the keys in two FP16 parts and the rest in FP32
- The inputs of a chunk of a block read 67 MB of FP32 products and write 67 MB, and the outputs read 67 MB and write 17. At the 307 GB/s of the memory that is 26 and 16 ms for the prompt, near what they take. Splash moves half and takes about half. This agrees with a bound by bytes, and does not prove it

**The form with fewer bytes, `state_rounded`.** The blocks of `state_blocks`, with the products of the chunk, the keys, queries, values and lines in BF16. A key is then one operand, so the scan needs two products in place of three for each part of the state, and the solve takes its products of keys in the matrix units. The state, the residuals and the factors keep two parts.

- **Why it counts again.** It was left out because its state is about 27,000 units of 2^-24 from f64 on made rows, against about 10. But on a real prompt the present state is already 3.8e6 units from that of plain steps, because the prompt's products round their rows to BF16. The two figures come from other rows, so the fidelity gate decides
- **Prediction.** Between 75 and 95 ms for the state of 4,096 tokens, which is 135 to 155 ms less than today's form
- **Falsifier.** The whole prompt gains less than 30 ms over `state_blocks`, or the gate fails
- In the emulation, over chunks of 130, 64, 16, 1 and 5 rows, its state is 34,814 units from f64 and its rows 50,146, as BF16 leaves them. After 2,048 rows its outputs are 3.7e-3 from ours, and Splash's 5.5e-3
- Whole prompt pass on the small model in the emulation: the rows differ by 2.8e-2 from those of the present kernels, against 9.8e-3 with `state_blocks`. The limit of 2e-2 did not foresee BF16 in this stage. The reference on the processor, with the same roundings and nothing else changed, moves by 2.2e-2: the products alone give 9.5e-3, the keys and queries 1.6e-2, the values 9.1e-3 and what the rows read 1.9e-2. The largest value moves by 0.37 in the kernels and 0.35 in the reference
- Block by block, the reference starts from the rows that the kernels read, so no rounding goes from one block into the next. Over 154 tokens in chunks of 64 rows a recurrent block gives 1.6e-3 to 1.7e-3 with the usual forms and with `state_blocks`, and 3.2e-3 to 3.8e-3 with `state_rounded`. The attention gives 3.0e-3 to 3.1e-3 with all three. The limit is 6e-3 (`each_mixer_alone_agrees`)
- **The error stops growing.** Distance from f64 on the processor with every rounding of the form, for the state and for the rows of the last chunk, over made rows with near keys and decays from 0.99999 to 1, the slowest of four sets. In thousandths of the value:

| Rows | 256 | 512 | 1,024 | 2,048 | 4,096 | 8,192 | 16,384 | 32,768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| State | 1.86 | 2.08 | 2.24 | 2.37 | 2.37 | 2.33 | 2.39 | 2.31 |
| Rows | 3.00 | 3.09 | 3.18 | 3.30 | 3.32 | 3.32 | 3.33 | 3.33 |

  Each new row rounds afresh, and the gates replace old content even where the decay is slow. The other three sets stay under 2.4 and 3.3 at every length. These are made rows, so the gate after long prompts still decides
- One value that rounds the other way can carry a token far off, so a limit for the whole does not hold: with 16 seeds that nudge each value by less than half a unit before it rounds, the reference moves by 1.0e-2 to 4.1e-2, and its largest value by 0.07 to 0.96. The token in the middle moves by 2.3e-2 at most, and the worst token by 0.20. So the test holds the token in the middle to 4e-2 and the worst one to 0.4, which a row from a wrong place passes. The kernels give 2.2e-2 and 9.0e-2 in the emulation
- If the gate fails, what the rows read goes back to FP32 first, because it adds the most error for 17 MB of a chunk of a block

**`state_rounded` on the Mac mini**, `844d5ca7`, swap flat, footprint 19.07 GB at most:

| Form, ms for 4,096 tokens, two runs | Inputs | Solve | Scan | Outputs | Whole |
| --- | ---: | ---: | ---: | ---: | ---: |
| `state_sums` | 30.5 | | 182.3 | 18.7 | 231.4 |
| `state_blocks` | 32.6 | 26.7 | 62.7 | 19.9 | 141.9 |
| `state_rounded` | 18.6 | 10.7 | 47.7 | 11.7 | 88.4 |
| Splash | 17.4 | 11.8 | 38.9 | 11.8 | 79.2 |

| First token, ms | `best` | `state_blocks` | `state_rounded` |
| --- | ---: | ---: | ---: |
| 4,000 tokens, median of four visits | 1,953.8 | 1,883.4 | 1,842.0 |
| 32,000 tokens, mean of two visits | 15,809.5 | 15,202.9 | 14,851.7 |

- The order of the arms turned around at each visit. Every arm got slower from the first visit to the last at 4,000 tokens, `best` from 1,907 to 1,993 ms. In each visit `state_rounded` is 86 to 151 ms ahead of `best`
- The usual fidelity gate passes: 95.56% of first choices and 96.13% of the odds, against 95.34% and 96.12% with `best`. Largest KL 4.50 and 6.61
- After a real prompt of 4,000 tokens the state is 1.59e6 units of 2^-24 from that of `best`, `state_blocks` 1.50e6, and plain steps 3.81e6. So BF16 adds little to what any change of rounding does
- Block by block the largest error is 3.9e-3, within 6e-3
- The inputs and outputs fell by 39% and 37% with half the bytes, which agrees with a bound by memory
- The scan is 9 ms behind Splash's. Differences left: safe math against fast math, zeros before the first product, and the scales set anew every 64 rows. `Tuning` makes arms of them for `prompt_state`; in the emulation they give the same bits, but for the scales

**The arms of the scan on the Mac mini**, `a2cbc85c`, medians of a chunk of 2,048 rows, two runs:

| Arm | Inputs | Scan | Whole | Output rows from `rounded` |
| --- | ---: | ---: | ---: | ---: |
| `rounded`, 2 SIMD groups, safe math | 9.32 / 9.31 | 23.84 / 23.83 | 44.34 / 44.18 | |
| Fast math | 9.04 / 9.03 | 23.80 / 23.82 | 43.74 / 43.79 | 1.2e-4 |
| A first product that writes | 9.35 / 9.31 | 26.65 / 26.62 | 47.07 / 47.13 | the same bits |
| Both | 8.99 / 9.00 | 26.59 / 26.73 | 46.76 / 46.73 | 1.2e-4 |
| 1 SIMD group | 9.33 / 9.30 | 27.57 / 27.50 | 48.14 / 48.26 | the same bits |
| 8 SIMD groups | 9.29 / 9.33 | 24.30 / 24.40 | 44.68 / 44.81 | the same bits |
| Scales never set anew, a control | 9.32 / 9.32 | 23.37 / 23.48 | 43.89 / 43.96 | 3.1e-5 |
| Splash | 8.68 / 8.68 | 19.50 / 19.49 | 39.57 / 39.73 | 6.3e-3 |

- No arm that keeps the bits is faster, so the form stays as it was. Four SIMD groups were not run
- None of these differences explains the 4.3 ms of the scan behind Splash. The new scales cost at most 0.5 ms of it. The cause is not known
- Fast math gains 0.4 to 0.6 ms a chunk, all in the inputs, about 1 ms of a prompt of 4,096 tokens. It changes the bits, so the fidelity runs of `844d5ca7` do not cover it. It waits for a fidelity run of its own
- `every_form_of_the_kernels_gives_the_same_rows` passes with the new limits: the token in the middle is 2.5e-2 off and the worst one 0.10

**Fidelity after long prompts**, Mac mini, `844d5ca7` over main at `98f3030d` with PR 181 and the attention of issue #177. A prompt, then 1,024 tokens in passes of 8 rows, four texts, first choices / odds against Splash:

| Prompt | Without | With `state_rounded` | Mark |
| --- | ---: | ---: | ---: |
| 8,000 tokens, the reply | 95.53 / 96.07% | 96.12 / 96.11% | 95.25 / 95.36% |
| 32,000 tokens, the reply | 94.17 / 94.01% | 94.34 / 94.10% | 94.03 / 93.93% |
| 8,000 tokens, rows of the prompt pass | 96.12 / 96.13% | 95.95 / 96.13% | 95.25 / 95.36% |
| 32,000 tokens, rows of the prompt pass | 93.75 / 93.88% | 93.65 / 93.93% | 94.03 / 93.93% |

- The replies pass at both lengths. Paired, over 8,192 positions, first choices move by +0.38 points (-0.04 to +0.79) and the odds by +0.06 (-0.11 to +0.23), so no loss was found
- At 32,000 tokens the first choices of the prompt pass are just under the mark with and without the form
- The maintainer decides whether it becomes the default, because it changes numerical behavior

At `2c7115c4` the 13 library tests of the prompt and the 8 of `tests/prompt.rs` pass on the Mac mini, `the_ends_of_the_chunks_change_no_bit` among them.

**No limits of its own.** Since #188 the test of the forms runs the reference with the experts that each form took. In the emulation, 64045ec4 merged, `state_rounded` is then 1.4e-2 off, where `best` is 1.2e-2 and the usual limit is 2e-2. Its token in the middle is 1.2e-2 off and its worst 3.4e-2. So swaps of nearly tied experts made most of the earlier 2.5e-2 and 0.10, and the form is held to the same limit as the others. The Mac mini gives the same 1.4e-2, and its 21 tests of the prompt pass at `7abbf419`.

**A second fidelity run**, 32,000 tokens, 12 new texts, 12,288 positions: the replies with `state_rounded` agree with Splash at 95.39% of first choices and 95.92% of the odds, over marks of 94.59% and 95.05%. Against the same engine without it they move by -0.32 points (-0.83 to +0.22, 98.75%), where the first run gave +0.38. So a small loss is open ([issue #191](https://github.com/ddonofrio/lwie/issues/191)).

**`state_joined`, as exact as the default.** Written before its first run on the Mac mini.

- **Where the difference lies.** Over 100,000 tokens, scaled from the table of 4,096, `state_sums` takes 5.65 s and Splash 1.93. The chain has 3.2 s of the 3.7 between them, because it runs on the ALUs and Splash's in the matrix units. The inputs have 0.3 and the outputs 0.2, which agrees with twice the bytes
- **What two FP16 parts cost.** The scan of `state_blocks` takes three products where Splash takes two. At 12e12 products a second they need about 52 ms for 4,096 tokens, and the kernel takes 62.7. So this stage looks bound by operations, and the other three by bytes
- **Mechanism.** Two kernels in place of four. One makes the keys and queries of a block and solves it, with the products of the keys in the matrix units and not on the ALUs. The scan makes its values from the products of the chunk, and norms and gates its own rows. Eight SIMD groups take a value head and share the squares of the rows after one barrier a block. The values, the factors and what the rows read no longer go through memory
- **Prediction.** 75 to 95 ms for the state of 4,096 tokens, against 231 with the default, 142 with `state_blocks` and 88 with `state_rounded`: 15 to 22 for the solve and 60 to 73 for the scan. Whole prompts gave `state_blocks` 80% to 87% of what the state alone gains, so 110 to 135 ms at 4,000 tokens, and 2.7 to 3.3 s of 100,000
- **Falsifier.** The state takes more than 120 ms, or the whole prompt gains no more than with `state_blocks`
- **Risk.** Its eight SIMD groups wait for each other once a block. In the scan of `state_rounded` eight in a threadgroup, without a wait, took 2% longer than two
- In the emulation the worst head is 3.8 units of 2^-24 from f64, with the default 4.2. Of 884,736 output values 190 are not the nearest BF16 to those of f64, with the default 156 and with `state_rounded` 490,911. A chunk of 216 rows leaves the bits of chunks of 128, 64 and 24
- In the whole pass on the small model it is 1.1e-2 from the reference, as the default is, with a limit of 2e-2. Each recurrent block alone gives 1.6e-3 to 1.7e-3, as the default does
- It rounds in other places than the default, so it changes bits, as `state_blocks` does

**`state_joined` on the Mac mini**, `20d52e8b`, swap flat, footprint 19.04 GB at most:

| Form, ms for 4,096 tokens, two runs | Inputs | Solve | Scan | Outputs | Whole |
| --- | ---: | ---: | ---: | ---: | ---: |
| `state_sums` | 30.5 | | 182.7 | 18.9 | 231.8 |
| `state_blocks` | 32.7 | 26.7 | 62.7 | 19.9 | 142.0 |
| `state_joined` | | 18.5 | 85.2 | | 103.2 |
| `state_rounded` | 18.7 | 10.8 | 47.8 | 11.8 | 88.4 |
| Splash | 17.4 | 11.8 | 39.0 | 11.9 | 79.3 |

| First token, ms | `best` | `state_joined` | `state_rounded` |
| --- | ---: | ---: | ---: |
| 4,000 tokens, median of four visits | 1,674.9 | 1,568.1 | 1,550.5 |
| 32,000 tokens, mean of two visits | 12,766.9 | 11,839.9 | 11,699.0 |

- It wins: 6.4% and 7.3% less than `best`. In every visit it is ahead of `best`, and `state_rounded` ahead of it
- The prediction for the state fails by 8 ms: 103 against 75 to 95. The solve is inside its range, and the scan takes 85 where at most 73 was expected. The whole prompt gains 107 ms at 4,000 tokens, just under the 110 expected. The falsifier of 120 ms is not reached
- On the M5 its worst head is 5.0 units of 2^-24 from f64, `state_blocks` 4.9 and the default 4.2. Of 884,736 output values 267 are not the nearest BF16, with the default 150. So it is slightly less exact than the default here, where the emulation has it slightly more exact
- At 4,000 tokens the three arms choose the same token, with another runner-up each. The margin is 1.75 with `best`, 0.30 with `state_joined` and 3.88 with `state_rounded`. One position decides nothing, so the gate counts how often the first choice changes
- The 13 library tests of the prompt and the 9 of `tests/prompt.rs` pass

**Arms of its scan.** Written before their first run. The scan takes 11 ms a chunk more than that of `state_blocks`. It moves 2.5 GB where that one moves 2.0, which is 1.7 ms at 307 GB/s, so bytes explain little of it.

- `-carry`: a lane reads seven products for four rows of a value, and the lanes together 28 where 19 differ. With this arm each reads its own four, and two shuffles pass on the rows before
- `-gather`: the output rows of two blocks wait for one barrier, so there are half as many
- Prediction: 1 to 4 ms a chunk for `-carry` and 0 to 3 for `-gather`. If neither gains 0.5 ms, the cause lies elsewhere, for example in the registers that the longer kernel needs
- In the emulation both leave the bits of `state_joined`

On the Mac mini, `305662c2`, medians of a chunk of 2,048 rows, two runs. The library test gives the same bits for all four:

| Arm | Scan | Whole |
| --- | ---: | ---: |
| `joined` | 42.72 / 42.65 | 51.79 / 51.81 |
| `-carry` | 40.58 / 40.61 | 49.57 / 49.57 |
| `-gather` | 44.39 / 44.31 | 53.32 / 53.46 |
| Both | 42.70 / 42.74 | 51.80 / 51.73 |
| `rounded` | 23.81 / 23.69 | 44.14 / 43.99 |
| Splash | 19.49 / 19.47 | 39.54 / 39.57 |

- `-carry` gains 2.1 ms a chunk, all in the scan, and is now the form itself: 99.1 ms for 4,096 tokens. `-gather` loses 1.6 ms and is taken out, so the barrier is not what holds the scan back
- About 7 of the 11 ms over the scan of `state_blocks` still have no known cause ([issue #205](https://github.com/ddonofrio/lwie/issues/205))

**The usual fidelity gate**, same commit, 4,096 positions, first choices / odds against Splash. Marks 94.51 / 95.07%:

| | All | Code | Prose |
| --- | ---: | ---: | ---: |
| `best` | 95.43 / 95.94% | 97.41 / 97.89% | 93.46 / 94.00% |
| `state_joined` | 95.56 / 96.10% | 97.61 / 98.00% | 93.51 / 94.19% |

- It passes, and no loss is seen. Largest KL 4.51 and 3.59
- Its first choice differs from that of `best` at 3.64% of positions, 1.8% of code and 5.5% of prose. Splash differs from itself between two routes at 3.56%. So it moves near ties about as often as another route of the same engine does

**Fidelity of `state_joined` after long prompts**, Mac mini, the joined tree `283ae761` with `20d52e8b`, the same texts in both arms. First choices / odds against Splash:

| | Positions | Without | With it | Mark | Difference, points |
| --- | ---: | ---: | ---: | ---: | --- |
| 8,000 tokens, the reply | 4,096 | 95.53 / 95.98% | 95.68 / 96.02% | 95.25 / 95.36% | +0.15 (-0.85 to +1.25) / +0.04 (-0.17 to +0.29) |
| 32,000 tokens, the reply | 12,288 | 95.50 / 95.95% | 95.32 / 95.90% | 94.59 / 95.05% | -0.18 (-0.79 to +0.39) / -0.05 (-0.22 to +0.13) |
| 8,000 tokens, rows of the prompt pass | | 96.14 / 96.11% | 95.63 / 96.15% | | -0.51 (-1.51 to +0.54) |
| 32,000 tokens, rows of the prompt pass | | 95.48 / 95.92% | 95.51 / 95.95% | | +0.02 (-0.60 to +0.67) |

- Both replies pass. The figure that decides, fixed before the run, is the mean of both routes at 32,000 tokens: -0.08 points (-0.46 to +0.32) and -0.01 (-0.11 to +0.10). So no loss is seen. A loss of up to 0.46 points is not ruled out
- Intervals are 98.75% for one route and 97.5% for the mean
- The report is in [pull request 213](https://github.com/ddonofrio/lwie/pull/213). The prompt pass at 8,000 tokens stays open ([issue #214](https://github.com/ddonofrio/lwie/issues/214))
- Small losses of several forms could add up. When `rounded_blocks` joins the default, a run of both forms against neither is still owed
- **Decision.** `state_joined` is the default. The maintainer approved that an improvement which only changes rounding stays on by default if it passes fidelity

**`state_joined` in short prompts**, Mac mini, `589598a6`, fan at its maximum, High Power. First token in ms, two processes with the arms in opposite order, 16 visits each. The testbed accepted every run, and shows no clock for prompts under a second:

| Tokens | Without | With it | Median of the paired differences | The same form twice |
| --- | ---: | ---: | ---: | ---: |
| 32 | 167.2 / 169.6 | 167.0 / 170.8 | -0.5 / +1.1 | -3.3 / +2.5 |
| 64 | 204.8 / 205.0 | 204.2 / 203.4 | +1.1 / -2.3 | -1.1 / -2.6 |
| 128 | 244.2 / 245.5 | 242.8 / 241.2 | -0.8 / -4.4 | -2.0 / -0.8 |
| 256 | 307.2 / 306.7 | 301.7 / 299.7 | -6.6 / -6.4 | +0.8 / -1.6 |
| 500 | 394.1 / 398.5 | 380.9 / 386.0 | -13.4 / -13.5 | -3.1 / -1.1 |
| 1,000 | 404.8 / 404.6 | 375.2 / 374.5 | -29.7 / -29.7 | +0.4 / -0.6 |

- It gains from 256 tokens on: about 2% at 256, 3% at 500 and 7% at 1,000. Up to 128 tokens the difference is inside the noise. No length shows a loss, so it is on at every length
- The state alone gains at each size, 30 blocks: 3.76 to 2.65 ms at 64 rows, 6.31 to 3.91 at 128, 12.09 to 7.10 at 256 and 27.26 to 13.30 at 512
- Each arm chose the same first token at every length. Two processes of each arm ran, where the guide asks for four between engines
- At this commit the 13 library tests of the prompt, the 9 of `tests/prompt.rs`, `long` and `speculation_device` pass. One test of `long` that takes minutes is marked as ignored and did not run

## History

- 2026-12-25 · Opened before the first run, with the kernels proved in the emulation.
- 2026-12-25 · Timed on the Mac mini. `state_sums` is the default.
- 2026-12-25 · Wrote the program that runs Splash's kernels over the same rows, as the design asked, and checked it in the emulation.
- 2026-12-25 · Timed Splash's kernels beside ours, and wrote `state_rounded`, off, checked in the emulation.
- 2026-12-25 · `state_rounded` won on the Mac mini and passed the usual gate. It is off until it passes after long prompts and copies of the state work with it.
- 2026-12-25 · Timed the arms of the scan. None that keeps the bits wins, and the cause of the gap to Splash stays open.
- 2026-12-25 · `state_rounded` passed after prompts of 8,000 and 32,000 tokens. Asked the maintainer whether it becomes the default.
- 2026-12-25 · Took out the limits that `state_rounded` had of its own.
- 2026-12-25 · A second fidelity run left `state_rounded` open. Wrote `state_joined`, off, and proved it in the emulation.
- 2026-12-25 · `state_joined` won on the Mac mini, with a scan slower than predicted. Wrote two arms of the scan that keep its bits.
- 2026-12-25 · `state_joined` passed the usual gate. Its lanes now pass the products of the values on, which won.
- 2026-12-25 · `state_joined` passed after prompts of 8,000 and 32,000 tokens and became the default.
- 2026-12-26 · Timed `state_joined` at 32 to 1,000 tokens. It gains from 256 on and loses nowhere.
- 2026-12-27 · In main (PR 204). `state_joined`, `router_shared` and `mixinject` met on the Mac mini as defaults on 26 December, in the joined tree `0e2ab156`: the 10 tests of `tests/prompt.rs` pass, and the prompt pass keeps 95.61% of first choices and 96.11% of the odds. That tree also holds open pull requests and the router forms of issue 211; main itself ran in the emulation only.
- 2026-12-29 · `state_blocks` left the code after [an independent review](https://github.com/ddonofrio/lwie/issues/191#issuecomment-8190712490). It takes 142 ms where `state_joined` takes 99 in the same run, and rounds as that one does. Its scan stays the faster one, which is a lead for [issue #205](https://github.com/ddonofrio/lwie/issues/205). [The last commit that has it](https://github.com/ddonofrio/lwie/tree/95430c05/modules/apple-m5-pro/qwen4/compute/src/prompt). `state_pairs` stays until short prompts are timed ([issue #319](https://github.com/ddonofrio/lwie/issues/319)).

## Next step

Find what the scan of `state_joined` spends 7 ms a chunk on (issue #205). Look for the 4.3 ms of the scan of `state_rounded` behind Splash.
