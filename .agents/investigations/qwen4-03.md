# QWEN4-03 · How many experts must stay resident?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

Raised by the Qwen4 design [QWEN4-01](qwen4-01.md).

## Explanation

Prediction: with 85% of experts resident, under 2% of expert uses miss after warm-up. Refuted above 10%. Full record in the [speed plan](../../modules/apple-m5-pro/qwen4/speed.md#qwen4-03--how-many-experts-must-stay-resident).

## Evidence

- Record: [speed plan](../../modules/apple-m5-pro/qwen4/speed.md#qwen4-03--how-many-experts-must-stay-resident)
- Store design: [memory plan](../../modules/apple-m5-pro/qwen4/memory.md#expert-store)
- **Missing.** Every device measurement. All figures are estimates from code reading.

## History

- 2026-12-23 · Opened with the record written before implementation.

## Next step

Build the trace tool of work package 3, record router choices with llama.cpp on the device and simulate the policies offline.
