# QWEN4-60 · Remove the jumps at the third and the ninth row of a pass

**Status.** Open · **Stage.** Prototype · **Scope.** Verify pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, 1 to 16 rows · **Opened.** 2026-12-24

## Reason

[QWEN4-40](qwen4-40.md) timed passes of every size. The third row costs 2.5 ms and the ninth 2.4, against 0.5 for the eighth. The best trees hold 3 to 6 rows on average, so the third row is paid in most passes. The work is in [issue 139](https://github.com/ddonofrio/lwie/issues/139).

## Explanation

| Field | Record |
| --- | --- |
| Observation | From 8 to 9 rows a pass grows by 2.46 and 2.51 ms with copies of one token, and by 2.41 and 2.38 in trees |
| Mechanism | The kernels are compiled for 1, 2, 4, 8 and 16 rows. The compiled size sets registers and threadgroup memory, the expert route and the n-gram products compute every row of it, and above 8 rows a product in the matrix units loads the second half of its 16 rows |
| Competing explanations | At 9 rows the shared expert of each block needs a second tile and is read twice. At 3 rows most dense products leave the registers for the matrix units. Neither depends on the compiled size |
| Prediction | If the size is the cause, passes of 3, 5, 6, 9, 10 and 12 rows get shorter with kernels compiled for 3, 5, 6 and 12. If a change of form is the cause, they stay as they are |
| Second mechanism | A tile of an expert has at most 8 rows, though its product has room for 16. With tiles of 16 the ninth row reads no expert again |
| Control | The kernels for the powers of two with tiles of 8. Passes of 8 rows run the same kernels in every arm |
| Inputs | Those of QWEN4-40: the same text, trees and copies |
| Invariants | A kernel for a size between keeps the form of the next power of two, so both sets compute the same products with the same rounding rules |
| Falsifier | No size gains more than two equal arms differ |
| Measurement | `verify_pass between`: each change alone, both together, and the forms for 2 rows in a pass of 3 for the dense products and the mixes, whole pass in twenty turns of mirrored order on one loaded model, then the parts, the time to compile and the footprint |
| Decision | A size stays where it shortens the whole pass by more than two equal arms differ. The parts name the piece to change next: 16-row tiles for the experts, or a choice of its own at 3 rows for the dense products and the mixes |

## Evidence

- [`Sizes`](../../modules/apple-m5-pro/qwen4/compute/src/dense_product.rs) names both sets, and `Settings::sizes` gives one to every piece of [the engine](../../modules/apple-m5-pro/qwen4/compute/src/engine/device.rs). The powers of two stay the default
- By reading, not measured: the loops of the register kernels and of the recurrent step end at the real rows, so a smaller size changes only their registers and threadgroup memory
- The parts of a pass, each in commands of its own, from [the record of the verify pass](../../benchmarks/results/qwen4-verify-pass/README.md) at `fc37c4b`. Milliseconds gained from one size to the next, trees / copies, means of two rounds:

| Part | 2 to 3 rows | 3 to 4 | 8 to 9 | 9 to 12 |
| --- | --- | --- | --- | --- |
| All | 2.59 / 1.58 | 1.41 / 0.67 | 2.29 / 2.45 | 1.98 / 1.40 |
| Experts | 1.40 / 0.48 | 0.80 / 0.09 | 1.20 / 1.36 | 1.65 / 1.10 |
| Products of the recurrent blocks | 0.49 / 0.46 | 0.47 / 0.45 | 0.29 / 0.32 | |
| Mixes | 0.35 / 0.34 | | 0.34 / 0.30 | |
| Head | 0.24 / 0.24 | | 0.14 / 0.13 | |

- So at 9 rows about half of the jump is in the experts, where copies show the second tile. The dense parts give about 1.1 ms and gain only about 0.3 from 9 to 12 rows, which fits the compiled size. The products of the recurrent blocks gain as much at 4 rows as at 3 with one kernel, so there the compiled size is not the cause
- The dense products alone, from the thread of [issue 120](https://github.com/ddonofrio/lwie/issues/120): Mac mini at `fe0fbac`, f32 rows, in a chain, medians of 12 rounds, milliseconds. The last column takes the fastest kernels compiled for three rows, picked by family

| Products | 2 rows | 3 | 4 | 8 | 9 | 16 | 3, picked |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Projections | 7.731 | 8.794 | 9.317 | 9.449 | 9.996 | 10.377 | 8.607 |
| All | 9.859 | 11.141 | 11.750 | 11.903 | 12.717 | 13.125 | 10.735 |

- So kernels of their own at three rows give the dense products 0.41 ms at most, 0.15 of it in the head

## History

- 2026-12-24: opened. The kernels for 3, 5, 6 and 12 rows are written behind the switch and wait for the Mac.
- 2026-12-24: the parts show the experts as half of the ninth row's jump. Tiles of 16 rows are written behind `Options::wide_tiles`. They change the last bits of a row, not its arithmetic, and agree with the reference in the emulator.
- 2026-12-24: the device test of the expert step could not see the shared expert, because its random weights were about 30 times smaller than those of the others. A kernel with zeros for half of its rows passed. The weights now have equal sizes, and that kernel fails.
- 2026-12-25: the dense products' times at three rows arrived. The whole pass with the new forms still waits for the Mac.
