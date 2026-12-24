# QWEN4-51 · Do LWIE's dense products lose to Splash's from 4 rows, and would BF16 rows close the gap?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels · **Opened.** 2026-12-24

## Reason

[Issue #120](https://github.com/ddonofrio/lwie/issues/120), step 1, from [issue #54](https://github.com/ddonofrio/lwie/issues/54). [QWEN4-31](qwen4-31.md) timed LWIE's products alone and compared them with Splash's figures from another program. The comparison from 4 rows on is an estimate.

## Explanation

| Field | Record |
| --- | --- |
| Observation | LWIE's projections take 5.16 ms at one row and 7.06 at 8, at once. In Splash's profile the same dispatches rise 0.7 ms from one to 8 rows, each alone. The design estimates that LWIE is about 0.6 ms behind at 4 rows |
| Mechanism | Splash gives its matrix units rows in BF16. LWIE's kernels read f32 and round. Competing explanations: Splash's order of the weights or its split of the work is better, or the two programs measured different things |
| Prediction | LWIE is level or ahead at 1 and 2 rows. Splash is ahead from 4 rows by 0.3 to 1 ms over the projections, and LWIE's kernels over BF16 rows close at least half of that |
| Limit of the gain | Reading the same bytes, an arm of the same run |
| Control | Splash's kernels at `4250b866`, from the library of its own build. LWIE's first arm repeated gives the noise |
| Inputs | Splash's two kernels for a dense matrix: up to 2 rows `gguf_column_a` (`linear_gguf_column.metal:178`), from 3 `gguf_matrix_a_m16` (`linear_gguf_matrix.metal:357`), and their f32 outputs for the head. Which one runs, and in how many parts, follows `bf16Projection` (`KernelSelection.cpp:282`), `columnSplits` (`:87`) and `matrixSplits` (`:131`) for 16 cores. Its own `gguf_repack` orders the weights of the real file. Both engines multiply the same random rows, all of them exact in BF16 |
| Invariants | Splash's products are within 5e-3 of f32 sums, as a root mean square for each row |
| Falsifier | LWIE's arm over f32 rows is within the noise of Splash's, or ahead, from 4 rows on |
| Measurement | As in QWEN4-31: GPU time of one command, at once and with a wait between each two products, 12 rounds in mirrored orders, two runs. The kernels over BF16 rows are chosen in a screen of four rounds and timed again in new rounds |
| Decision | A gap counts if its median exceeds five times the median of the repeated arm's and all rounds agree in its sign. If BF16 rows close part of it, steps 2 to 5 of the issue follow. If they do not, the difference between the kernels is the next question |

What the comparison leaves out:

- The matrices that Splash keeps as F32 or BF16, which it runs with other kernels: the router and the index. The four inject rows of each down matrix too, so both engines run 256 of its 260 outputs.
- Splash's combined dispatches. In a pass it runs queries with alpha and beta, and queries with keys and values, in one dispatch (`gguf_column_fused`, `gguf_matrix_fused_m16`), and parts of the stream mixes with the product (`_l`, `_u`). Here each matrix is a dispatch of its own in both engines. So a chain here has more waits than either engine's pass.
- Outputs differ as in the engines: LWIE writes f32, and Splash BF16 except for the head.

## Evidence

- [The paired mode](../../modules/apple-m5-pro/qwen4/compute/examples/dense_time/run/paired.rs) and [Splash's side of it](../../modules/apple-m5-pro/qwen4/compute/examples/dense_time/run/splash.rs)
- [Commands](../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#time-the-dense-products)

- [The rows and the kernels that write and read them](../../modules/apple-m5-pro/qwen4/dense-products.md#rows-in-bf16), step 2 of the issue
- [The timing of whole passes](../../modules/apple-m5-pro/qwen4/compute/examples/verify_pass/bf16.rs), step 4. For step 3, `block_chain` in the mode `mixes`, `recurrent_step` and `attention_time` have an arm that writes BF16

## The kernels before the products

The mixes, the recurrent step and the attention can store their rows in BF16, and the expert step needs no change: no dense product reads its row, and its router already rounds a copy for the experts. A form that writes both f32 and BF16 would serve only the five blocks whose mixed row the draft reads, so it is not built.

In the CPU emulation of Metal each kernel stores the rounded value of what it stores in f32, and the products in the matrix units give the same bits over both. On the small model of the tests, passes of 8 and 9 rows keep every bit of the scores, the captured rows, the recurrent state and the stored keys and values, for each kind of row alone and for all.

## The family that rises most

[Issue #130](https://github.com/ddonofrio/lwie/issues/130) puts half of the rise with the rows of a pass in one family, the recurrent in-projection (Q5_K, 2,048 to 12,288). From 8 rows it runs in the matrix units, where [QWEN4-31](qwen4-31.md) found almost the same time at every number of rows. So the decoding of the codes should bind, which no run has shown yet.

Splash's kernel for the same products differs from LWIE's in two ways that could matter, read in its source and not timed:

- It subtracts the zero point with the minimum in one fused operation (`gguf_staged.h:17`). LWIE takes 16 off each code first.
- The units read its rows from memory in BF16 (`gguf_matrix_tile.h:57`), as LWIE's `direct` arms do. Its authors measured 10% to 39% more time with the rows loaded into registers and other changes together, on an M6 (`gguf_matrix_tile.h:36`).

The mode `decode` times these arms, each over the rows of f32, of BF16 and of BF16 read directly:

| Arm | What changes | Bits |
| --- | --- | --- |
| `offset` | The minimum takes the zero point too, so four subtractions for each four weights go away | Last bit of a weight |
| `unpacked` | The same, and one operation unpacks and converts four codes | Last bit of a weight |
| `half` | The weights are computed in FP16. The scale rounds once more, except in Q8_0 | Q8_0 keeps them |
| `blocks` | A part takes 256 inputs at a time, so that the places of the scales in a header are known when the kernel compiles | Another order of the sums |
| `short` | Tiles of 8 rows in place of 16, for passes of up to 8 | The same |
| `late` | The units multiply the codes as int8, and the scales go to the sums | Other bits: the weights no longer round to FP16 |
| `late-held` | The same with the codes in registers, so nothing is copied | The same |
| `decode-only`, `undecoded` | Only the decoding, or only the product. They tell which part binds | No product |

In the emulation all of them stay within the limits of the matrix units, and `half` for Q8_0 and `short` keep every bit.

`late` is the one that takes the work away and not only makes it cheaper. A scale and a minimum serve 32 inputs of a column, or 16 in Q6_K. So a lane applies them to at most 16 sums and not to 32 weights, and nothing converts the codes to floats. They read their values of a product where Splash found them on this chip, because asking the library for each place cost Splash up to 25% more time (`gguf_prefill_int8_tile.h:73-75`). The lanes only put the bits of a Q5_K or Q6_K code together in a byte, 16 codes at a time. The codes of Q8_0 are the operand as they lie in memory. The attention multiplies rows in BF16 by int8 the same way, which ran on the device. Splash decodes these three formats to FP16 when it generates (`gguf_matrix_tile.h:23-31`). It multiplies int8 codes of Q8_0 only when it reads a prompt, with rows in int8 too (`gguf_prefill_int8_tile.h:2-6`). In the emulation the products of `late` stay within the limits, and rows of f32, of BF16 and of BF16 read directly give the same bits.

**Target**, from issue #120: the 30 in-projections within 0.3 ms of their read at 3 and 4 rows. They take 2.6 to 2.8 ms against 1.75 in [QWEN4-31](qwen4-31.md).

The arms run for every family of coded weights, and then for all the matrices of a pass at once, so that a way that wins for one matrix and loses for others shows it. `operands` in `src/dense_product.rs` switches a winner on, by matrix, number of rows and kind of row. The second half of a mix takes the decoding too, and `block_chain` in the mode `mixes` times it there. The first half multiplies each weight by the norm, so it stays as it is.

With `operands` changed for a trial, the small model of the tests stays within its limits in the emulation in each of three settings: `offset` with `direct` and `short`, `half` with `blocks`, and `unpacked` with `blocks` and `direct`. The last one swaps two experts whose scores are less than 1e-3 apart, which the test accepts.

One idea is not built: another order of the header of Q5_K in the arranged matrix, with the four fields of a run side by side. It needs a run first that shows how much of the time the headers take.

## History

- 2026-12-24 · Opened with the program. It type-checks, and no device has run it.
- 2026-12-24 · Added the kernels that write BF16 and the option of the engine, off by default. They ran in the emulation only.
- 2026-12-24 · Added the arms that decode in other ways, after issue #130. They ran in the emulation only.
- 2026-12-24 · Added the arms `late` and `late-held`, which decode nothing. They ran in the emulation only.

## Next step

One turn of 55 minutes on the M5 Pro, in this order:

1. The device tests and the check `dense-bf16`. The tests compare every arm with the scalar products, and with them the places where the late arms expect the units' values.
2. The mode `decode` over the recurrent in-projection alone (`decode 12 Q5_K-2048-12288`), which answers the target.
3. The paired mode, twice.
4. The mode `decode` over the other matrices and the whole pass.
5. The mode `between`, for [issue #139](https://github.com/ddonofrio/lwie/issues/139): which kernels a pass of three rows should take.
6. The writers: `block_chain` in the mode `mixes`, `recurrent_step` and `attention_time`.
7. `verify_pass` in the mode `bf16`, twice, and `plain_step score --rows 8` with and without `--bf16 8`, whose scores have to be equal.

A winner has to fit the 32 KiB of a threadgroup over both kinds of row. In a trial, the late form of the output matrices fitted at 9 rows only with rows of BF16, so the two kinds took different kernels and some bits moved. With one kernel for both, every bit held.
