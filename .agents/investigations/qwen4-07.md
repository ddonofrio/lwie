# QWEN4-07 · Can exact vocabulary selection prune a 4-bit head?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

Raised by the Qwen4 design [QWEN4-01](qwen4-01.md).

## Explanation

Prediction: at most 10% of rows scored in greedy mode with a bound from the block scales. Refuted above 50%. Record in the [speed plan](../../modules/apple-m5-pro/qwen4/speed.md#qwen4-07--exact-vocabulary-selection-on-a-4-bit-head) and the [Splash study](../../modules/splash/qwen4.md#vocabulary-selection).

## Evidence

- Record: [speed plan](../../modules/apple-m5-pro/qwen4/speed.md#qwen4-07--exact-vocabulary-selection-on-a-4-bit-head)
- Related: [VOCAB-01](vocab-01.md)
- **Missing.** Every device measurement. All figures are estimates from code reading.

## History

- 2026-12-23 · Opened with the record written before implementation.

## Next step

Offline bound test on final hidden rows recorded by the trace tool.
