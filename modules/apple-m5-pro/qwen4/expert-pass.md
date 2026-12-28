# The fastest way to run a routed expert

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the module](README.md) · Journal entries [QWEN4-18](../../../.agents/investigations/qwen4-18.md), [19](../../../.agents/investigations/qwen4-19.md), [20](../../../.agents/investigations/qwen4-20.md), [21](../../../.agents/investigations/qwen4-21.md), [22](../../../.agents/investigations/qwen4-22.md), [23](../../../.agents/investigations/qwen4-23.md), [24](../../../.agents/investigations/qwen4-24.md), [25](../../../.agents/investigations/qwen4-25.md), [26](../../../.agents/investigations/qwen4-26.md) and [27](../../../.agents/investigations/qwen4-27.md) · [Issue #52](https://github.com/ddonofrio/lwie/issues/52)

Store each expert in the `tiles` layout, encode the shared expert first, and run both products in one dispatch with `tiles-walk-chained-once-split2`, at every number of rows. When an expert is missing, run it in the file's order and convert it beside the down products. The kernels match the scalar decoders within the limits below, and the layout takes the bytes of the file. Every result here is about isolated kernels, not about an engine, and the chained kernel is not measured with missing experts.

**Against Splash's fastest pass, ours is 6% to 7% faster at one row, level at two and 2% to 5% slower from three.** Splash runs that pass only with every expert resident. Against the form that it runs while experts stream from the SSD, ours is [4% to 12% faster](#against-splash) at every number of rows.

GPU time of 40 blocks, without the shared expert, on 2026-12-24:

| Step | Experts in a block | Only reading the bytes | File's order, best kernel | `tiles-walk-split4` |
| --- | ---: | ---: | ---: | ---: |
| 2 rows | 13 | 3.13 ms | 3.66 ms | **3.51 ms** |
| 4 rows | 19 | 4.51 ms | 5.72 ms | **5.25 ms** |
| 8 rows | 28 | 6.69 ms | 8.52 ms | **7.69 ms** |
| 1 row | 8 | 1.99 ms | **2.24 ms** | 2.29 ms |

Splash's normal cycles check 3.5 to 4.6 rows on average, so the row of 4 matters most. [The comparison with Splash](#against-splash) covers 1 to 6 and 8 rows, with the shared expert.

## The work

A block routes each row to 8 of 256 experts and adds a shared one. A routed expert is a gate and an up matrix of 2,048 inputs by 512 outputs in IQ4_XS, and a down matrix of 512 by 2,048 in Q4_K: 1,703,936 bytes. The pass computes `down · (SiLU(gate · x) * (up · x))`.

[Splash's profile](https://github.com/ddonofrio/lwie/pull/72) gives the figures to beat for 40 blocks: about 11.9 ms at 8 rows on 28 distinct experts, and 4.3 ms at one row on 8. Reading the bytes at the stated 307 GB/s takes 6.4 and 1.8 ms.

## Layouts

[The arrangement](compute/src/expert.rs) and [its test](compute/tests/expert.rs) run on any machine. All five hold the same bytes, so none changes how many experts fit in memory. The question of the issue about a layout that is faster and larger does not arise.

| Layout | Order | Conversion on a miss |
| --- | --- | --- |
| `file` | As the GGUF stores it | None: the SSD read can end in the expert's slot |
| `planes` | All codes of a matrix, then all its headers | Yes |
| `columns` | 32 rows side by side, then the headers in the same order | Yes |
| `nibbles` | Gate and up as in the file. In down, each 32 rows keep the 32 codes of a group in 16 consecutive bytes, side by side, and then their headers | Of down, 35% of the bytes, inside the slot |
| `tiles` | `columns` for gate and up, `nibbles` for down | Yes, from a staging buffer |

**Gate and up in Splash's order, 64 rows side by side for each 32 inputs, are not in the code.** A prompt gains about 1 ms from it and a reply of one row loses 0.06 ms a pass ([QWEN4-86](../../../.agents/investigations/qwen4-86.md)).

In both formats, 64 consecutive inputs of a row lie in 32 consecutive bytes of codes. That is why the file's order needs no preparation.

## Methods

[The kernels](compute/src/expert_pass.metal) run over each layout.

| Method | Idea |
| --- | --- |
| `rows` | A SIMD group computes one output at a time. Each lane keeps its own 64 inputs in registers and goes through the outputs, so the inputs are read once and not once for each output |
| `walk` | A lane computes one output over all inputs, as Splash does at one and two rows |
| `matrix` | The M5's matrix units multiply 16 rows by 32 columns. A lane decodes and scales the weights first, as Splash does from three rows |
| `matrix-late` | The same, with the scale applied to each sum of 32 products. The codes stay exact, and each lane decodes the scales of one column for all |
| `matrix-int8` | `matrix-late` with the codes as int8, which the matrix units also accept against BF16 rows |
| `mixed` | `rows` for tiles of one and two rows, `matrix` from three. `mixed-late` uses `matrix-late` |

With `nibbles` and `tiles`, every method reads down in another way: the matrix units load its 4-bit codes from memory and convert them, and the lanes only scale each sum of 32 products. The M5 accepts this for plain 4-bit integers, so it fits Q4_K and not the uneven values of IQ4_XS. The method in the name then applies to gate and up.

`rows` and `walk` apply each scale once for 32 products, where Splash scales every weight. The names add these choices:

| Suffix | Choice |
| --- | --- |
| `split2`, `split4`, `split8` | That many SIMD groups share 32 outputs of gate and up. For `matrix` and `walk`, one half of them computes gate and the other up, and from four each takes a part of the inputs. `rows` divides the outputs. All are `mixed`, with the table of code pairs in threadgroup memory |
| `walk-split4` | The same, with `walk` in place of `rows` for one and two rows |
| `from2`, `from3` | Tiles below that many rows compute down with `rows` and not with the matrix units |
| `chained` | Both products in one dispatch. Down waits for the hidden rows of its own expert only |
| `chained-loaded` | `chained` without the copy of the hidden rows. The lanes load them, so the matrix units take every weight of down from registers |
| `chained-staged`, `chained-once` | The two changes to it that [the results](#both-products-in-one-dispatch) describe |
| `direct` | The matrix units read the int8 codes of the shared expert from the file's blocks |
| `shared` | With the shared expert. With pieces, `nibbles` and `tiles` then compute down as `from3` does |

## Correctness

[The fixture](compute/examples/expert_fixture.rs) takes 16 experts of the real file, one of each of 16 blocks, and a shared one. It computes eight rows with the scalar decoders of issue #47 and sums in f64. The device check compares every output of every kernel, for tiles of 1 to 8 rows, in three groupings of dispatches. The error is the root mean square of the difference over that of the result, for each route.

| Kernels | Limit | Reason |
| --- | ---: | --- |
| Hidden rows in FP32 | 1e-5 | Only the order of the sums differs |
| Hidden rows in BF16, exact codes | 1e-3 | A sum near a tie can round to the other BF16 value |
| Hidden rows in BF16, weights scaled in FP16 | 5e-3 | Each weight is rounded once more, which moves more ties |

Before the device, the kernel source ran in an emulation of the 32 lanes on the CPU, over random blocks. The largest errors were 3.6e-7, 1.3e-4 and 2.2e-3 in the order of the table. The emulation takes the operand places of the matrix units from Splash's documentation, which the device then confirmed.

**On the device**, on 2026-12-24 with macOS 27.2.1, every kernel in the tables below passed over real experts, in five checks as the kernels grew. The largest errors were 7.6e-7, 1.0e-4 and 3.3e-3. Against hidden rows that are not rounded, BF16 costs 2.2e-3 with exact codes and 2.3e-3 with scaled weights, so the rounding of the hidden rows dominates and the one of the weights adds little. Two forms failed there. `matmul2d` refuses products of fewer than 8 rows, and a product of 8 rows by 16 columns with int8 codes from memory compiled but gave wrong sums. The second was most likely our own error, found later by reading: the call swapped the number of outputs and of inputs, which differ only with 16 columns. The corrected product, `tiles-walk-split2-direct`, passes on the device. It is slower than the split kernels.

The matrix units take FP16, int8 and uint8 weights from registers. They take 4-bit weights only from memory, where 17 cases of small integers gave exact sums.

## Measurement

One command runs 40 blocks. No expert repeats inside a command and each round reads others, so the weights come from memory. A block waits for the one before, as in the model.

| Case | Rows | Routed experts in a block |
| --- | ---: | ---: |
| `same-1`, `same-2`, `same-4`, `same-8` | 1, 2, 4, 8 | 8, which all rows share |
| `step-2`, `step-4`, `step-8` | 2, 4, 8 | 13, 19 and 28, as Splash's steps touched |
| `step-1-shared`, `step-8-shared` | 1, 8 | 8 and 28, and the shared expert |

`same-1` is also the plain step of one row. In the other steps a synthetic popularity spreads the rows, so about half of the experts have one row.

- **Bound.** `read only` reads the same experts and computes nothing.
- **Dispatches.** `each` uses one dispatch for each expert. `free` removes the waits between blocks and shows what they cost. It is a diagnostic, because the model cannot run so.
- **Outside reference.** Splash's `gguf-moe-benchmark` at `4250b866`, in the same three formats. It draws its own routes and its layer adds the router, the grouping and the shared expert, so it is a reference point and not a paired comparison.

Rules fixed before the run:

- Every arm runs in every round, in mirrored orders. A visit is one unmeasured command and the median of three.
- The first kernel runs twice in a round. The spread of that difference is the noise.
- A difference counts if its median exceeds five times the noise's median and all rounds agree in its sign.
- A layout that needs conversion wins only if its gain exceeds the cost of converting the experts that miss, 14 to 26 in a cycle of code.
- A method that wins at some row counts is used at those.

The third rule applies to a kernel against the first of its run. Between two other kernels the tables compare medians of the same run, and the text says "faster" only where the ranges of the 12 rounds do not overlap or a second run repeats the order.

## Results

Milliseconds of GPU time for 40 blocks, medians of 12 rounds. The first four columns come from the run of 14:45 UTC. The columns with the shared expert come from the runs of 14:50 and 15:00.

| Kernel | 2 rows | 4 rows | 8 rows | 1 row | 1 row and shared | 8 rows and shared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Only reading the routed bytes | 3.11 | 4.49 | 6.65 | 2.02 | 2.01 | 6.84 |
| `file-rows` | 4.04 | 8.17 | 15.52 | 2.76 | 3.37 | 22.27 |
| `file-mixed` | 4.06 | 6.62 | 9.60 | 2.76 | 3.41 | 10.86 |
| `file-split4` | 3.67 | 5.76 | 8.50 | 2.23 | 2.56 | 9.21 |
| `file-split8` | 3.76 | 5.97 | 8.88 | 2.22 | 2.65 | 9.50 |
| `file-walk-split4` | 3.89 | 5.86 | 8.73 | 2.45 | 2.72 | 9.48 |
| `columns-split4` | 3.85 | 5.90 | 8.65 | 2.31 | 2.66 | 9.32 |
| `columns-walk-split4` | 3.74 | 5.55 | 8.21 | 2.26 | 2.52 | 8.90 |
| `nibbles-split4` | **3.52** | 5.48 | 8.00 | 2.29 | 2.56 | 8.96 |
| `tiles-split4` | 3.63 | 5.62 | 8.25 | 2.38 | 2.66 | 9.16 |
| `tiles-walk-split4` | **3.52** | **5.32** | **7.78** | 2.29 | 2.54 | **8.72** |
| `tiles-walk-split4-from2` | 3.70 | 5.43 | 7.90 | 2.23 | | |
| `columns-walk-split2` | 3.75 | 5.87 | 8.66 | **2.19** | | |

Two more processes gave `tiles-walk-split4` 5.28 and 5.25 ms at 4 rows and 7.71 and 7.69 at 8, with the same order of the best kernels.

With the shared expert, `nibbles` and `tiles` were built as `from3`. Without it, `from3` takes 8.01 ms at 8 rows where the plain form takes 7.78, so their last column is not their best form.

**Conversion on a miss.** A GPU command that rewrites 14, 20 or 26 experts takes 0.06, 0.09 and 0.11 ms for `nibbles` and 0.18, 0.26 and 0.34 ms for `tiles`. Its bytes match the scalar arrangement. Against the file's order at 8 rows, `tiles` gains 0.73 ms and pays at most 0.34. Against `nibbles` it gains 0.22 to 0.26 ms and pays 0.12 to 0.23 more, so the two are close when a step misses often. `nibbles` also converts inside the slot, so the SSD read needs no other buffer. These conversions ran alone, not beside SSD reads.

**How many experts fit.** The same number, since no layout changes the size. Codes widened to int8 for gate and up would take 2.8 MB an expert. Reading 28 of those alone would take about 11 ms, more than the whole pass takes now, so that layout was not built. A store of 6,000 slots, 10.2 GB, costs no measurable time over one of 1,536: 7.73 against 7.69 ms at 8 rows.

**What gave the time**

| Choice | At 8 rows | At 1 row |
| --- | --- | --- |
| Matrix units from 3 rows | 15.5 to 9.6 ms | not used |
| Gate and up split among four SIMD groups | 9.5 to 8.5 ms | 2.44 to 2.23 ms |
| 4-bit codes of down read by the matrix units | 8.5 to 8.0 ms | 2.23 to 2.29 ms, slower |
| Interleaved gate and up, with `walk` below 3 rows | 8.0 to 7.8 ms | 2.29 ms, equal |
| Table of code pairs in threadgroup memory | 9.6 to 9.5 ms | 2.76 to 2.44 ms |

**What did not**

- `matrix-late` and `matrix-int8` lose 5% to 40% to `matrix`, except on `columns` at one and two rows where neither is of use. The exact codes cost more shader work than they save.
- Eight pieces are slower than four from 2 rows on.
- One dispatch for each expert costs up to 6% at 4 and 8 rows and about nothing at one and two.
- The experts with most rows first helped the unsplit kernels by 2% to 7%. With four pieces it costs 2% to 8% at 4 and 8 rows. The shared expert first saves 3% in a step of one row.
- `chained` is slower than two dispatches on `tiles`, by 7% to 13%. On `columns` the two are level.
- `direct` is slower than the split kernels for the shared expert.
- `planes` beat the file's order by 7% at 4 rows and lost 11% at one row, both without pieces. `tiles` already keeps headers apart from codes, so `planes` was not run with pieces.

The waits between dependent dispatches still take about 0.8 ms of the 7.7 at 8 rows, and 0.4 of the 2.3 at one.

## Against Splash

One program runs Splash's own kernels, from the library of its build at `4250b866`, and ours over the same experts and routes, in mirrored orders. Milliseconds of GPU time for 40 blocks with the shared expert, medians of 12 rounds in each of two runs on 2026-12-24.

| Rows | Routed experts | Splash, chained | Splash, two dispatches | Ours | Ours, shared expert first |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 2.43 / 2.53 | 2.42 / 2.46 | 2.49 | **2.38 / 2.38** |
| 2 | 13 | **3.78 / 3.84** | 3.96 / 4.03 | 3.96 / 3.98 | 3.87 / 3.89 |
| 3 | 16 | **4.61 / 4.67** | 5.00 / 5.03 | 5.18 / 5.19 | 4.84 / 4.87 |
| 4 | 19 | **5.40 / 5.43** | 6.15 / 6.16 | 6.03 / 6.03 | 5.70 / 5.74 |
| 5 | 22 | **6.11 / 6.16** | 6.72 / 6.74 | 6.76 / 6.80 | 6.51 / 6.53 |
| 6 | 24 | **6.62 / 6.64** | 7.15 / 7.18 | 7.33 / 7.33 | 7.09 / 7.10 |
| 8 | 28 | **7.71 / 7.61** | 8.33 / 8.32 | 8.55 / 8.49 | 8.26 / 8.22 |

Ours is `tiles-walk-split4` in its form `from3` at one row and `from1` from two. The one-row time without the shared expert first is of the second run only. The same kernel twice in a round differed by at most 0.02 ms, and by 0.09 at 8 rows in the first run.

- **Chaining is what wins.** Splash's chained pass takes 0.05 to 0.63 ms less than our two dispatches from two rows. Without waits between dispatches, both kernels take the same time at 5 to 8 rows, 7.21 and 7.22 ms at 8, and ours takes less below. The difference is our wait between gate and up and down, not the arithmetic.
- **At one row ours leads by 2% to 5%.** In the second run single rounds went both ways, so the lead is small.
- **Splash does not chain while experts stream from the SSD** (`runtime/ops/MoE.cpp:308`). It then runs the two dispatches of the third column, in which ours is 1% to 7% faster up to 6 rows. At 8 rows the first two runs give ours 1% and a third gives Splash 0.4%, so they are level. This compares medians of the same run, not pairs of a round. [The chained form](#both-products-in-one-dispatch) is compared by pairs.
- **The shared expert first always helps ours**, by 0.08 to 0.34 ms in the forms of the table.
- **Errors.** Splash rounds gate, up, the hidden rows and the output to BF16. Against a reference that rounds the same, it differs by at most 3.9e-3, under the limit of 5e-3.

### Both products in one dispatch

Our first chained kernels were slower than two dispatches from three rows, 9.23 against 8.37 ms at 8. They copy the hidden rows to threadgroup memory. Three changes followed, each timed on the device:

| Form | Change | Behind Splash at 4 rows | At 8 rows |
| --- | --- | ---: | ---: |
| `tiles-walk-split4-from1` | Two dispatches | 0.32 / 0.31 | 0.70 / 0.64 |
| `chained-loaded` | The lanes load the hidden rows, in threadgroups of two SIMD groups | 0.36 / 0.36 | 0.66 / 0.62 |
| `chained-staged` | Each lane decodes the scales of one column of down for the four that use them, as Splash does | 0.19 / 0.20 | 0.38 / 0.34 |
| `chained-once` | A lane finds its row and clears the unused rows once, not at every step | **0.11 / 0.19** | **0.42 / 0.33** |

Milliseconds behind Splash's chained pass, medians of the differences in each round. The first three forms ran together and the last ran later, beside `chained-staged`. There it gained 0.06 to 0.08 ms at 3 and 4 rows, and at most 0.07 at the others, where the noise is as large.

The last form with the shared expert first, GPU ms of 40 blocks in two runs on 2026-12-24, and its difference in each round:

| Rows | `tiles-walk-chained-once-split2` | Against Splash, chained | Against Splash, two dispatches |
| ---: | ---: | ---: | ---: |
| 1 | 2.33 / 2.32 | **-0.18 / -0.15** | **-0.14 / -0.15** |
| 2 | 3.84 / 3.82 | -0.01 / -0.02 | **-0.19 / -0.22** |
| 3 | 4.87 / 4.91 | 0.17 / 0.21 | **-0.18 / -0.26** |
| 4 | 5.54 / 5.66 | 0.11 / 0.19 | **-0.63 / -0.74** |
| 5 | 6.31 / 6.39 | 0.10 / 0.22 | **-0.54 / -0.49** |
| 6 | 6.99 / 6.96 | 0.19 / 0.24 | **-0.36 / -0.39** |
| 8 | 8.20 / 8.07 | 0.42 / 0.33 | **-0.52 / -0.53** |

Splash's chained kernel twice in a round differed by up to 0.10 ms, and by 0.14 at 8 rows. The same form over `columns` is level with `tiles`. What still separates ours from Splash's from three rows is not known.

### What may close the gap

Read side by side, Splash's chained kernel (`runtime/metal/kernels/shared/moe_gguf.metal:466` and `common/moe_matrix_tile.h` at `4250b866`) and ours take the same tiles, threadgroups and products. These differences remained. [The kernel](compute/src/expert_pass.metal) got a macro for each, and [whole passes](../../../benchmarks/results/qwen4-expert-forms/README.md) decided. [QWEN4-67](../../../.agents/investigations/qwen4-67.md) keeps the record.

| Form | Change | Splash has it | Bits | State |
| --- | --- | --- | --- | --- |
| `narrow` | The 4-bit codes of down stay the low bits of FP16 numbers, which saves their conversion, and Q8_0 weights are scaled in FP16 | Yes | Same | **On** |
| `wide`, arm `step32` | The matrix units take 32 inputs at a time, with half as many products | Not here | Same on the M5 Pro | **On**, counts from 3 rows |
| `ahead` | A lane loads the next 64 codes before it multiplies | Yes | Same | **On** |
| `rounded`, arm `output16` | The outputs are BF16: half the bytes to write and for the sum to read | Yes | Each output rounds once more | **On**. Passes of 1, 2, 4 and 8 rows stay within the fidelity marks |
| `tiled_shared`, arm `shared-tiles` | The shared expert has 32 rows side by side, and a lane loads eight codes at once in place of four loads of two | Yes | Same | Out. It saves 0.08 to 0.11 ms of a whole pass at 2 rows and up to 0.09 at 4, and loses 0.07 to 0.08 at one. Two other kernels for one row lose as well. All sizes read the same matrices, and a second copy takes 134 MB |
| `lean` | The parts of a pass share threadgroup memory: 4.2 KB a threadgroup in place of 8.3 | In part, 6 KB or less | Same | Out. It loses 0.1 to 0.2 ms from 4 rows on |
| `turns2` | A threadgroup of down computes 128 outputs, so half as many start and wait | Only in two dispatches | Same | Out. It loses at every size |
| `sorted` | The shared expert first, then the experts with most rows, so that short tiles end the block | No | Same | Not built into the route: no clear gain |
| `short_route` | Less code chooses the experts and writes their lists | Not compared | Same in the tests | **On** up to 4 rows. It saves 0.03 to 0.08 ms of a whole pass ([QWEN4-65](../../../.agents/investigations/qwen4-65.md)) |

**`narrow`, `wide`, `ahead` and `rounded` together save 0.21, 0.27, 0.53 and 0.62 ms of a whole pass at 1, 2, 4 and 8 rows, on the engine with every later piece.** Alone, with `tiled_shared`, the pass is 4% to 9% faster than Splash's chained kernel at every size. The engine's expert step has the forms in `Form`.

## Where the opening is

[Splash's profile](https://github.com/ddonofrio/lwie/pull/72) puts 11.9 ms of an 8-row cycle in the expert passes, with every expert resident and no host steps. The same passes take 7.6 to 7.7 ms here when chained and 8.3 in two dispatches. So about 4 ms come from what surrounds the kernel. The waits for the SSD come on top, 2.3 to 4.3 ms in the median cycle of the code prompts, and so does most of the repack.

**The number of dispatches does not explain it.** Extra dependent dispatches that do almost nothing cost 1.0 to 1.2 µs each: 640 of them add 0.66 to 0.75 ms. The 850 dispatches of a cycle would take about 1 ms. What costs is the tail of a heavy pass, while the last threadgroups end and the other cores idle. Removing all waits saves 1.3 ms at 8 rows and 0.5 at one, over 80 waits, so about 16 and 6 µs each. The rest of the 4 ms is still unexplained.

For LWIE this means that heavy passes should overlap or chain, and that small dispatches may stay apart.

## Steps that miss experts

Extra milliseconds over the same step of `tiles` with no expert missing, for 40 blocks with the shared expert, in two runs on 2026-12-24. The missing experts fall in random blocks.

| Step, missing experts, SSD reads | `tiles` converted before the block | `tiles` converted beside the resident experts | `tiles` run in the file's order, then converted | All in the file's order |
| --- | ---: | ---: | ---: | ---: |
| 1 row, 14, none | 0.32 / 0.36 | 0.27 / 0.26 | 0.25 / 0.29 | **0.11 / 0.05** |
| 1 row, 14, 2 GB/s | 0.33 / 0.32 | 0.29 / 0.32 | 0.31 / 0.24 | **0.22 / 0.18** |
| 1 row, 14, full speed | 0.21 / 0.22 | 0.22 / 0.20 | 0.16 / 0.13 | **0.06 / 0.01** |
| 4 rows, 14, none | 0.27 / 0.23 | 0.31 / 0.31 | **0.15 / 0.13** | 0.45 / 0.44 |
| 4 rows, 14, 2 GB/s | 0.21 / 0.24 | 0.29 / 0.27 | **0.11 / 0.14** | 0.44 / 0.41 |
| 4 rows, 26, none | 0.41 / 0.41 | 0.54 / 0.53 | **0.24 / 0.23** | 0.43 / 0.42 |
| 4 rows, 26, 2 GB/s | 0.42 / 0.42 | 0.63 / 0.52 | **0.26 / 0.21** | 0.45 / 0.38 |
| 8 rows, 26, none | 0.38 / 0.43 | 0.53 / 0.53 | **0.28 / 0.25** | 0.70 / 0.72 |
| 8 rows, 26, 2 GB/s | 0.42 / 0.41 | 0.57 / 0.50 | **0.24 / 0.28** | 0.73 / 0.65 |
| 8 rows, 26, full speed | 0.36 / 0.39 | 0.56 / 0.53 | **0.19 / 0.24** | 0.66 / 0.74 |

- **Run the missing expert in the file's order and convert it beside down.** It is the cheapest form at 4 and 8 rows, in two runs. It was not predicted, so an engine has to repeat it. No block waits for a conversion.
- **Do not convert beside the resident experts.** That is dearer than before the block at 4 and 8 rows, against the prediction.
- **At one row the file's order costs least.** With 14 missing experts it beats the best form of `tiles` by 0.1 to 0.2 ms. A slot has one order, but the conversion can wait for a command after the step. Two later runs of that form were too noisy at one row, with rounds of 4 to 5.6 ms around medians of 3, to order the arms.
- **A conversion after the step pays only on an idle GPU.** At 4 rows with 14 misses the step alone costs 0.02 to 0.09 ms, against 0.10 to 0.16 when it converts beside down. Both commands together cost 0.23 to 0.28.
- **`nibbles` gains nothing here.** Its best form costs 0.24 to 0.46 ms, more than the third column at 4 and 8 rows.
- **Reads are nearly free for the GPU.** At 2 GB/s a step without missing experts takes up to 1.5% longer at 4 and 8 rows, and at full speed, 7.8 GB/s, 3% to 4%. The one-row steps vary by more than that between the runs.

The program copies the missing experts with the CPU just before each command. An engine reads them from the SSD into the same buffer.

## Commands

With `Conversion::Later`, the bits of a pass depend on what the store holds, so compare the bits of passes only with another conversion.

Use an idle Mac with Splash's server and `lwied` stopped. From [the compute library](compute/README.md):

```sh
OUT="$HOME/lwie-expert-pass"
MODEL=/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
KERNELS=file-rows,file-mixed,file-split4,columns-walk-split4,nibbles-split4,tiles-split4,tiles-walk-split4
mkdir -p "$OUT"
cargo run --release --locked --example expert_fixture -- "$OUT/fixture" "$MODEL"
swiftc -O tests/expert_pass_metal.swift -o "$OUT/expert_pass"
"$OUT/expert_pass" probe src/expert_pass.metal "$OUT/fixture" | tee "$OUT/probe.txt"
"$OUT/expert_pass" check src/expert_pass.metal "$OUT/fixture" | tee "$OUT/check.txt"
"$OUT/expert_pass" convert src/expert_pass.metal "$OUT/fixture" | tee "$OUT/convert.txt"
"$OUT/expert_pass" time src/expert_pass.metal "$OUT/fixture" --only "$KERNELS" | tee "$OUT/time.txt"
"$OUT/expert_pass" time src/expert_pass.metal "$OUT/fixture" --slots 6000 \
  --only tiles-walk-split4 --cases same-1,step-8 | tee "$OUT/time-large.txt"
"$OUT/expert_pass" beside src/expert_pass.metal "$OUT/fixture" "$MODEL" | tee "$OUT/beside.txt"
"$OUT/expert_pass" beside src/expert_pass.metal "$OUT/fixture" "$MODEL" --cases rows-1-misses-14,rows-4-misses-14 | tee "$OUT/beside-later.txt"
"$OUT/expert_pass" compare src/expert_pass.metal "$OUT/fixture" SPLASH/build/splash.metallib | tee "$OUT/compare.txt"
LOADED=columns-walk-chained-loaded-split2-shared,columns-walk-chained-loaded-split4-shared
LOADED=$LOADED,tiles-walk-chained-loaded-split2-shared,tiles-walk-chained-loaded-split4-shared
LOADED=$LOADED,tiles-walk-chained-staged-split2-shared,tiles-walk-chained-once-split2-shared,tiles-walk-split4-from1-shared,tiles-walk-split4-shared
"$OUT/expert_pass" compare src/expert_pass.metal "$OUT/fixture" SPLASH/build/splash.metallib --only "$LOADED" | tee "$OUT/compare-chained.txt"
```

The forms of [the gap](#what-may-close-the-gap) run beside Splash's kernel, and [`verify_pass experts`](compute/DEVELOPMENT.md) times them in whole passes:

```sh
cargo test --release --locked --test expert_forms -- --nocapture | tee "$OUT/forms-check.txt"
"$OUT/expert_pass" compare src/expert_pass.metal "$OUT/fixture" SPLASH/build/splash.metallib --only forms | tee "$OUT/forms-1.txt"
"$OUT/expert_pass" compare src/expert_pass.metal "$OUT/fixture" SPLASH/build/splash.metallib --only forms | tee "$OUT/forms-2.txt"
```

Each layout named takes a store of 1,536 experts, 2.6 GB. The last line uses one store of 6,000, 10.2 GB, close to the size that the engine will hold. The raw logs of 2026-12-24 stay on the maintainer's Mac, in `.build/qwen4-expert-evidence`. Swap did not grow in any run.

`beside` and `compare` check every output against the scalar decoders before they time it. `SPLASH` is the folder of a built Splash at `4250b866`. `probe` asks the compiler which operand types the matrix product takes from registers.
