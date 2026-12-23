# QWEN4-01 · Run Qwen4-35B-A3B faster than Splash on 24 GiB

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

The maintainer asked on 2026-12-23 for Qwen4-35B-A3B as the next supported model, running on the Mac mini faster than Splash runs it there. Follows [SPLASH-05](splash-05.md).

## Explanation

The [design](../../modules/apple-m5-pro/qwen4/README.md) verifies the architecture against Splash 1.9.1 and llama.cpp, plans memory for 24 GiB and names the levers: no separate draft model, direct reads of missed experts, exact vocabulary selection. QWEN4-02 to QWEN4-07 hold the measured questions.

## Evidence

- Design: [README](../../modules/apple-m5-pro/qwen4/README.md), [architecture](../../modules/apple-m5-pro/qwen4/architecture.md), [memory](../../modules/apple-m5-pro/qwen4/memory.md), [speed](../../modules/apple-m5-pro/qwen4/speed.md), [work packages](../../modules/apple-m5-pro/qwen4/work.md)
- Sources: Splash `4250b866`, llama.cpp `fb681a34`
- **Missing.** The published configuration and the GGUF header, which the study host cannot reach. Every device measurement.

## History

- 2026-12-23 · Opened with the record written before implementation.

## Next step

The maintainer decides the four open points of the design. Then the header dump and the baseline QWEN4-02.
