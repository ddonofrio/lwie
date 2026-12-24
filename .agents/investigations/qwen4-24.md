# QWEN4-24 · Run both products of an expert in one dispatch

**Status.** Confirmed · **Stage.** Device test · **Scope.** Routed and shared experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels, every expert resident. The gain is smaller than predicted · **Opened.** 2026-12-24

## Reason

[Issue #52](https://github.com/ddonofrio/lwie/issues/52), part of [#41](https://github.com/ddonofrio/lwie/issues/41). After [QWEN4-23](qwen4-23.md) the waits still take 0.9 ms of 7.7 at 8 rows and 0.4 of 2.3 at one. Splash's benchmark gives its own passes 2.35 ms for one row with the shared expert, against 2.46 to 2.54 for ours, with one wait in a block where ours has two.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Each block waits twice: after gate and up, and after down |
| Mechanism | In one dispatch, the threadgroups of down start beside the last ones of gate and up. An atomic count for each expert tells when its hidden rows are complete |
| Competing explanation | Copying the hidden rows to threadgroup memory, the coherent writes and the polling cost as much as the wait. The wait at the end of the block stays |
| Prediction | At least 3% less than the same kernels in two dispatches, at one row and at 8 rows on 28 experts |
| Control | `tiles-walk-split4` and `file-walk-split4`, which run the same products in two dispatches |
| Inputs | Those of [QWEN4-18](qwen4-18.md) |
| Invariants | The limits of the protocol. No threadgroup waits without a bound for another |
| Falsifier | No row count gains more than the noise |
| Measurement | The [protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md) |
| Decision | The faster form for each row count goes to [#54](https://github.com/ddonofrio/lwie/issues/54) |

## Evidence

- [Kernel](../../modules/apple-m5-pro/qwen4/compute/src/expert_pass.metal) `lwie_expert_pass`
- [Results](../../modules/apple-m5-pro/qwen4/expert-pass.md#results). `tiles-walk-chained` takes 8.51 ms against 7.69 at 8 rows and 2.59 against 2.29 at one

## History

- 2026-12-24 · Opened after the runs of QWEN4-23, with the record written before the run.
- 2026-12-24 · Rejected. One dispatch is 7% to 13% slower on `tiles` and level on `columns`. The kernel copies the hidden rows to threadgroup memory, since the matrix units cannot read coherent memory, and that copy or the size of the joint kernel costs more than the wait.
- 2026-12-24 · Splash's chained kernel ran in one program with ours, in [QWEN4-26](qwen4-26.md). It beats our two dispatches from two rows, by 0.6 ms at 8, and our chained kernels stay slower from three rows. So chaining pays, and our form of it does not.
- 2026-12-24 · Reopened. What changed: the lanes load the hidden rows from coherent memory, so nothing is copied, and the matrix units take every weight of down from registers. Threadgroups have two SIMD groups, as Splash's, or four. Prediction: from 3 rows, one of these forms beats `tiles-walk-split4-from1` by at least 3% and comes within 2% of Splash's chained pass, both with the shared expert first. Falsifier: neither is faster than the two dispatches by more than the noise at 4 and 8 rows. In the emulation the error is 2.2e-3, as before.
- 2026-12-24 · `chained-loaded` alone was level with the two dispatches from three rows. Two more changes were made during the same turn on the Mac, after its first results: the scales of down decoded once for each column, and each row found once. Both pass the device check with an error of 3.3e-3.
- 2026-12-24 · Confirmed that one dispatch is faster. With the scales decoded once, it takes 5.61 ms against 5.75 at 4 rows and 8.14 against 8.45 at 8, in each of two runs. The predicted size failed: the gain is 2.3% to 2.5% at 4 rows and none at 3, and the best form stays 2% to 5% behind Splash's chained pass from three rows. The last form was not timed beside the two dispatches in one run.

## Next step

Time the chained form with missing experts in the engine's step, [#84](https://github.com/ddonofrio/lwie/issues/84). Then find what still separates it from Splash's kernel, by exchanging one product at a time.
