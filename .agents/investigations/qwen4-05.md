# QWEN4-05 · Does the model's prediction block draft well enough to replace a draft model?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

Raised by the Qwen4 design [QWEN4-01](qwen4-01.md).

## Explanation

Prediction: at least 2.0 accepted tokens per trunk pass on the coding prompt. Refuted below 1.5 at the best depth. Full record in the [speed plan](../../modules/apple-m5-pro/qwen4/speed.md#qwen4-05--draft-with-the-prediction-block).

## Evidence

- Record: [speed plan](../../modules/apple-m5-pro/qwen4/speed.md#qwen4-05--draft-with-the-prediction-block)
- Related: [SPLASH-06](splash-06.md), [SPLASH-04](splash-04.md)
- **Missing.** Every device measurement. All figures are estimates from code reading.

## History

- 2026-12-23 · Opened with the record written before implementation.

## Next step

Acceptance by draft depth from llama.cpp `draft-mtp` or the scalar reference, once the header dump confirms the block is available.
