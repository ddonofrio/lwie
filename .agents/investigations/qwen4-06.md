# QWEN4-06 · Does one fused kernel per mix beat separate dispatches?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

Raised by the Qwen4 design [QWEN4-01](qwen4-01.md).

## Explanation

Prediction: a mix under 8 µs at one row, under 0.7 ms a token in total. Full record in the [speed plan](../../modules/apple-m5-pro/qwen4/speed.md#qwen4-06--fused-mixes).

## Evidence

- Record: [speed plan](../../modules/apple-m5-pro/qwen4/speed.md#qwen4-06--fused-mixes)
- **Missing.** Every device measurement. All figures are estimates from code reading.

## History

- 2026-12-23 · Opened with the record written before implementation.

## Next step

Kernel benchmark in work package 4.
