# QWEN4-04 · Is a direct read into a file-layout slot cheaper than stage and repack?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

Raised by the Qwen4 design [QWEN4-01](qwen4-01.md).

## Explanation

Prediction: a miss costs the read time plus at most 50 µs, and decoding the stored blocks in registers stays within 3% of a reordered layout. Full record in the [speed plan](../../modules/apple-m5-pro/qwen4/speed.md#qwen4-04--direct-reads-into-file-layout-slots).

## Evidence

- Record: [speed plan](../../modules/apple-m5-pro/qwen4/speed.md#qwen4-04--direct-reads-into-file-layout-slots)
- Related: [SPLASH-07](splash-07.md)
- **Missing.** Every device measurement. All figures are estimates from code reading.

## History

- 2026-12-23 · Opened with the record written before implementation.

## Next step

Kernel and read benchmarks in work package 5.
