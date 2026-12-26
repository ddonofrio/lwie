# SPEC-03 · Do passes of eight rows cost about what one row does in the matrix units?

**Status.** Open · **Stage.** Implementation · **Scope.** Joint passes of several requests, OmniCoder-9B Q8_0 on Apple M5 Pro · **Opened.** 2026-12-26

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

**The shapes.** A shape is `positions:hold:parts:lanes` in the sweep. *Hold* is how the units get the rows: `bf16` and `fp16` round them in registers, `stored` reads BF16 from memory after a rounding dispatch, which the timing includes. Two more forms keep the FP32 positions and round the weights alone: `fp32` in the units, if Metal takes that type, and `simd` with SIMD-group matrices of 8 by 8, llama.cpp's way. The turn counts the first choices of every form, so speed and choices decide together. *Parts* are the SIMD groups that split the inputs, and *lanes* the groups of 16 rows. The sweep times 4, 8, 16, 32 and 48 rows, since [issue #224](https://github.com/ddonofrio/lwie/issues/224) depends on the wide ones.

## Evidence

- [The kernels](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_matrix.metal), [their shapes](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_matrix.rs) and [the checks](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_matrix_check.rs)
- **Emulated on Linux, 2026-12-26.** 142 kernels, every layout with 2 to 48 rows, against sums in FP64 over made matrices of 32 by 512 and 96 by 1,024. The root mean square of the error is at most 4.6e-3 of the size of a row with BF16 and 5.9e-4 with FP16, both for gate times up. With FP32 positions it is at most 4.1e-4 in the units and 3.1e-4 in SIMD-group matrices, which comes from the weights. The emulator places the operands as earlier runs found them on the M5 Pro and says nothing about speed.
- **The exact products on the Mac, 2026-12-26**, `measure_multi_position_projections_in_place`, one process, without the steady testbed, so provisional: 29.8, 29.8, 30.7, 45.5 and 89.2 ms at 1, 2, 4, 8 and 16 rows. From 4 to 8 rows they add 14.7 ms, as the constants said, of the 21 that a step adds.
- **Missing.** Everything about the new kernels on the device: the compiler, the places of the operands, the distance on the real weights, every time and the first choices.

## History

- 2026-12-26 · Opened with the kernels, off by default. No device has run them.
- 2026-12-26 · The review of pull request #225 asked for the forms that round less, and that a pass which verifies drafts keep the exact products until its accepted drafts are measured. Both are in.
- 2026-12-26 · The exact products take 14.7 ms more at 8 rows than at 4, so they are the main cause of the slow step.

## Next step

Run on the Mac, about 25 minutes: the distance, the times of the shapes, whole steps and the first choices ([commands](../../modules/apple-m5-pro/qwen3.5/compute/README.md#matrix-products-of-joint-passes)). Put in `spec_matrix::EIGHT` the shape of each layout that is fastest among the forms that keep 98% of the first choices.
