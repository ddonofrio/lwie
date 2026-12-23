# QWEN4-02 · What does Splash reach with Qwen4-35B-A3B on this device?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

Raised by the Qwen4 design [QWEN4-01](qwen4-01.md). The maintainer set it as the number to beat.

## Explanation

The maintainer's launch records 103.9 and 110.3 tokens/s on code with the settings of the [reference configuration](../../modules/apple-m5-pro/qwen4/baseline.md#reference-configuration). The [baseline protocol](../../modules/apple-m5-pro/qwen4/baseline.md#baseline-protocol) measures it again in three series, determines the noise from an A/A pilot and derives the number of runs from it.

## Evidence

- Protocol: [target and baseline](../../modules/apple-m5-pro/qwen4/baseline.md#baseline-protocol)
- **Missing.** The measurement. The recorded rates come from the launch notes and were not repeated.

## History

- 2026-12-23 · Opened with the record written before implementation.
- 2026-12-23 · The maintainer fixed the frame: the baseline is his Splash launch, every setting equals it, fidelity is 98% against Splash. The first design was withdrawn as a restatement of Splash's techniques. The design is split into tasks.

## Next step

Run the protocol when the device is free. The result is the number every later entry compares against.
