# SPEC-03 · Do passes of eight rows cost about what one row does in the matrix units?

**Status.** Confirmed · **Stage.** Device test · **Scope.** Joint passes of several requests, OmniCoder-9B Q8_0 on Apple M5 Pro · **Opened.** 2026-12-26

## Reason

[Issue #223](https://github.com/ddonofrio/lwie/issues/223). Eight requests of 10K without MTP generate at 131.0 tokens/s in LWIE and 154.5 in llama.cpp, in the two rounds of [pull request #222](https://github.com/ddonofrio/lwie/pull/222) on the steady testbed. LWIE leads with 1, 2 and 4. A follow-up of [PARALLEL-01](parallel-01.md) and [SPEC-01](spec-01.md).

## Explanation

| Field | Record |
| --- | --- |
| Observation | A step takes 31.6, 33.3, 39.9 and 61.1 ms at 1, 2, 4 and 8 requests in LWIE, and 32.9, 38.0, 42.4 and 51.8 in llama.cpp |
| Mechanism | The exact kernels at eight rows are two SIMD groups that each read the same weights for four rows, with FP32 sums in the lanes. The arithmetic then binds, not the read. The engine's constants put about 14.6 ms of the 21 between 4 and 8 rows in the products, and 5.5 in four more attentions. Competing explanation: the attentions of the requests, which run one after another, or the work of each row outside the products |
| Prediction | The products of a pass take at most 4 ms more at 8 rows than at one, against about 18 now. The step at eight requests of 10K falls from 61 ms to 45 to 48, which is 167 to 178 tokens/s |
| Limit of the gain | Reading the weights once: 8.43 GB, 28 ms at 300 GB/s |
| Control | The exact kernels at 1, 4, 8 and 16 rows in the same process, with a second arm at 8 for the noise. In whole steps, the same session with the products switched by turns |
| Inputs | Every projection of the 32 layers and the vocabulary. Whole steps and choices over the Python and Don Quixote fixtures |
| Invariants | A pass of one sequence keeps the exact kernels and the bits of plain steps. The memory stays the same, but for the code of four kernels |
| Falsifier | The products at 8 rows save under 9.3 ms, what a tie with llama.cpp needs. Or `Exact(8)` less `Exact(4)` is far from 14.6 ms, and then the products were not the cause |
| Measurement | `matrix_products_measured_in_place` and `matrix_products_measured_in_whole_steps` in at least four processes on the [steady testbed](../../benchmarks/steady.md). Only runs with its accepted verdict count |
| Decision | On by default for joint passes of five to eight rows if whole steps gain in every process and 98% of the first choices are those of plain steps, beside what the exact products give with four and eight requests. The answers of eight requests are compared with the stored reference before any result is published. Then the battery's eight requests run beside llama.cpp again |

**Why the matrix units and not llama.cpp's form.** llama.cpp multiplies 8×8 SIMD-group matrices (`mul_mv_mma.metal` at `7b923e60`). The products of Qwen4 on this chip already run in the matrix units, where Q8_0 of 4,096 inputs and 2,048 outputs took 1.277, 1.336 and 1.370 ms at 1, 8 and 16 rows ([QWEN4-51](qwen4-51.md)). So 8 rows should cost near one, and 16 little more.

**What it gives up.** The units round. In the forms that the engine can use, a position becomes BF16 or FP16, and in every form a weight (code times scale) FP16. The sums stay FP32. So a joint pass no longer gives the bits of plain steps, and a reply can differ from the one its request gets alone.

**The shapes.** A shape is `positions:hold:parts:lanes` in the sweep. *Hold* is how the units get the rows: `bf16` and `fp16` round them in registers, `stored` reads BF16 from memory after a rounding dispatch, which the timing includes. Another form, `simd`, keeps the FP32 positions and rounds the weights alone, with SIMD-group matrices of 8 by 8, llama.cpp's way. The turn counts the first choices of every form, so speed and choices decide together. Where FP16 holds a position, a value past 65,504 becomes 65,504. *Parts* are the SIMD groups that split the inputs, and *lanes* the groups of 16 rows. The sweep times 4, 8, 16, 32 and 48 rows, since [issue #224](https://github.com/ddonofrio/lwie/issues/224) depends on the wide ones.

## Evidence

- [The kernels](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_matrix.metal), [their shapes](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_matrix.rs) and [the checks](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_matrix_check.rs)
- **Emulated on Linux, 2026-12-26.** 142 kernels, every layout with 2 to 48 rows, against sums in FP64 over made matrices of 32 by 512 and 96 by 1,024. The root mean square of the error is at most 4.6e-3 of the size of a row with BF16 and 5.9e-4 with FP16, both for gate times up. With FP32 positions it is at most 4.1e-4 in the units and 3.1e-4 in SIMD-group matrices, which comes from the weights. The emulator places the operands as earlier runs found them on the M5 Pro and says nothing about speed.
- **The exact products on the Mac, 2026-12-26**, `measure_multi_position_projections_in_place`, one process, without the steady testbed, so provisional: 29.8, 29.8, 30.7, 45.5 and 89.2 ms at 1, 2, 4, 8 and 16 rows. From 4 to 8 rows they add 14.7 ms, as the constants said, of the 21 that a step adds.
- **Distance on the Mac, 2026-12-26**, revision `dc544b0b`, every projection of the model. The largest root mean square of any matrix is 3.98e-3 of the size of a row with BF16, 6.2e-4 with FP16 and 4.1e-4 with SIMD-group matrices. The units accept FP32 positions and give wrong sums with the operands in these places, so that form is out.
- **Products of a pass on the Mac, 2026-12-26**, the same revision, steady testbed, every run accepted. Medians in ms, four processes at 8 rows and two at 16:

| Rows | Exact | `bf16`, 8 parts | `bf16`, 16 parts | `fp16`, 8 parts | `stored`, 16 parts | `simd`, 8 parts |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 29.8 to 29.9 | | | | | |
| 4 | 30.8 to 30.9 | | | | | |
| 8 | 45.3 to 45.5 | 33.6 to 35.0 | 33.2 to 33.6 | 33.7 to 35.0 | 32.6 to 32.8 | 41.4 to 41.5 |
| 16 | 88.9 to 89.0 | 35.6 | | 35.5 to 35.7 | | |

  At 16 rows, `stored` with 8 parts takes 33.4 to 33.5 and `simd` with 4 parts 84.2. FP16 saves about 11 ms at 8 rows, past the 9.3 that a tie needs. SIMD-group matrices save 3.9 and don't reach it.
- **Whole steps on the Mac, 2026-12-26**, revision `1aac7d0a`, eight sequences of 10,000 tokens, steady testbed, four processes, all accepted:

| Process | Exact, ms | Matrix units, ms |
| ---: | ---: | ---: |
| 1 | 60.728 | 49.676 |
| 2 | 60.716 | 49.730 |
| 3 | 60.686 | 49.646 |
| 4 | 60.698 | 49.681 |

  That is 131.8 and 161.0 tokens/s. The step misses the predicted 45 to 48 ms: the products save the 11 ms that they save alone.
- **First choices, same revision.** Eight texts, four starts in Python code and four in Don Quixote. Of 2,048 positions after 512 tokens, 99.85% are those of plain steps, and after 2,000 tokens all 2,048. The exact products give 100% with four and eight requests. BF16 gives 99.80% and 100%.
- **Replies, same revision.** The eight replies of 1,024 tokens equal the stored reference token for token, in one accepted process.
- **Beside llama.cpp, same revision.** Eight requests of 10,000 tokens and 1,024 more each, MTP off, steady testbed. Six processes in the order shown, all accepted, and every reply equals the reference:

| Process | Engine | Request, s | Tokens/s | Step, ms |
| ---: | --- | ---: | ---: | ---: |
| 1 | LWIE, matrix units | 107.774 | 159.66 | 50.107 |
| 2 | llama.cpp `7b923e60` | 128.067 | 154.53 | 51.771 |
| 3 | LWIE, exact | 119.352 | 130.86 | 61.134 |
| 4 | LWIE, exact | 119.174 | 130.89 | 61.119 |
| 5 | llama.cpp `7b923e60` | 128.026 | 154.61 | 51.743 |
| 6 | LWIE, matrix units | 107.708 | 160.06 | 49.981 |

  LWIE generates 3.4% faster than llama.cpp, where it was 15% slower, and the whole request takes 16% less time.

- **With positions cut at the largest FP16**, revision `2eaced1c`, 2026-12-26, every process accepted. Whole steps at 10,000 tokens, two processes for each number of requests:

| Requests | Exact, ms | Matrix units, ms |
| ---: | ---: | ---: |
| 5 | 55.288 and 55.262 | 44.536 and 44.437 |
| 8 | 60.717 and 60.711 | 50.079 and 50.006 |

  The cut takes about 0.35 ms of the step of eight. The first choices keep their 99.85% and 100%.
- **How far the inputs stay from 65,504**, same revision, 6,400 positions that cover both texts: at most 121.9 in the row blocks, 51.1 for gate and up, 351.6 for the down projection and 51.9 for the vocabulary. The smallest margin is 186 times. A value past the limit gives the products of 65,504, bit for bit.
- **The default by itself**, same revision: with no variable set, one process of eight requests takes 50.3 ms a step, generates 158.9 tokens/s and gives eight replies equal to the reference. The exact products take 61.1.

## History

- 2026-12-26 · The final review of pull request #225 asked how far the inputs stay from the largest FP16. The kernels now cut at it, so no pass turns infinite, and `matrix_inputs_stay_far_below_the_largest_fp16` measures the margin: 186 times. Five requests gain 11 ms a step, as eight do.
- 2026-12-26 · **Confirmed.** Eight requests without MTP pass llama.cpp in both pairs of processes. The predicted step of 45 to 48 ms was too low: it takes 49.6 to 50.1.
- 2026-12-26 · On by default in sessions of five sequences or more on the M5 Pro: whole steps gain 11 ms in every process, and the choices pass the mark.
- 2026-12-26 · The form with FP32 positions in the units is out of the source.
- 2026-12-26 · First times on the Mac. FP16 positions become the engine's form: they take the time of BF16 and round eight times finer. The sixteen parts of three layouts were timed alone with BF16 only. The whole steps, the choices, the replies and the runs beside llama.cpp all use the engine's shapes, with FP16 in them.
- 2026-12-26 · Opened with the kernels, off by default. No device has run them.
- 2026-12-26 · The review of pull request #225 asked for the forms that round less, and that a pass which verifies drafts keep the exact products until its accepted drafts are measured. Both are in.
- 2026-12-26 · The exact products take 14.7 ms more at 8 rows than at 4, so they are the main cause of the slow step.

## Next step

Eight requests with MTP stay behind llama.cpp, since a pass has no room for their drafts. [Issue #224](https://github.com/ddonofrio/lwie/issues/224) widens it. `stored` with FP16 values in place of BF16 would join the finer rounding to the fastest form. It isn't written.
