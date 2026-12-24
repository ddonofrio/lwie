# QWEN4-23 · Split gate and up finer, and order the experts of a block

**Status.** Confirmed · **Stage.** Device test · **Scope.** Routed and shared experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels · **Opened.** 2026-12-24

## Reason

[Issue #52](https://github.com/ddonofrio/lwie/issues/52), part of [#41](https://github.com/ddonofrio/lwie/issues/41). In the first run, the same kernels without waits between blocks took 7.4 ms instead of 9.6 at 8 rows, and 2.1 instead of 2.8 at one row. Splash's kernels, whose SIMD groups each take gate or up, needed 2.35 ms for one row with the shared expert against 3.31 for ours.

## Explanation

| Field | Record |
| --- | --- |
| Observation | A SIMD group of ours computes 32 outputs of gate and of up, over 70 KB of weights. At one row, a block has 128 such groups |
| Mechanism | Every block ends when its slowest SIMD group does. Shorter groups, and the longest experts started first, leave less of the GPU idle at the end. At one row, more groups also keep more reads in flight |
| Competing explanation | The wait is the fixed cost of a barrier, which no split changes. Smaller groups also repeat the reads of the inputs |
| Prediction | Two pieces take at least 5% less than one, at one row and at 8 rows on 28 experts. The longest experts first takes 1% to 5% less at 8 rows and nothing at one |
| Control | The same kernels with one piece and with the experts in the order of their routes |
| Inputs | Those of [QWEN4-18](qwen4-18.md) |
| Invariants | The limits of the protocol. Splitting changes no byte of the store |
| Falsifier | No row count gains more than the noise |
| Measurement | The [protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md) |
| Decision | The best number of pieces for each row count goes to [#54](https://github.com/ddonofrio/lwie/issues/54) |

## Evidence

- [Kernel](../../modules/apple-m5-pro/qwen4/compute/src/expert_pass.metal), macro `PIECES`, and the grouping `sorted` of its [program](../../modules/apple-m5-pro/qwen4/compute/tests/expert_pass_metal.swift)
- [Results](../../modules/apple-m5-pro/qwen4/expert-pass.md#results). Against one piece, `file-split2` takes 2.22 ms instead of 2.44 at one row and 8.92 instead of 9.45 at 8, and `file-split4` 8.50

## History

- 2026-12-24 · Opened after the first run of QWEN4-18 to 22, with the record written before the second run.
- 2026-12-24 · Confirmed. Two pieces save 9% and 6%, and four save more from 4 rows. The second prediction failed: with four pieces, the longest experts first cost 2% to 8% at 4 and 8 rows. The shared expert first saves 3% at one row.

## Next step

The best number is four pieces. Steps of 3, 5 and 6 rows are not measured.
