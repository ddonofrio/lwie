# QWEN4-01 · Run Qwen4-35B-A3B faster than Splash on 24 GiB

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

The maintainer asked on 2026-12-23 for Qwen4-35B-A3B as the next supported model, running on the Mac mini faster than Splash runs it there. Follows [SPLASH-05](splash-05.md).

## Explanation

The [design](../../modules/apple-m5-pro/qwen4/README.md) fixes the frame: the settings of the maintainer's Splash launch, 98% agreement with Splash, and a baseline measured on this device. [Where the advantage is](../../modules/apple-m5-pro/qwen4/opportunities.md) prices one request on this machine in bytes and ranks six places to look. Each is a design task with its own ticket. QWEN4-02 to QWEN4-09 hold the questions.

## Evidence

- Design: [README](../../modules/apple-m5-pro/qwen4/README.md), [target and baseline](../../modules/apple-m5-pro/qwen4/baseline.md), [opportunities](../../modules/apple-m5-pro/qwen4/opportunities.md), [architecture](../../modules/apple-m5-pro/qwen4/architecture.md)
- Sources: Splash `4250b866`, llama.cpp `fb681a34`, the maintainer's launch script and notes on the device
- **Missing.** The header of the model file and every device measurement. All figures are estimates on paper.

## History

- 2026-12-23 · Opened with the record written before implementation.
- 2026-12-23 · The maintainer fixed the frame: the baseline is his Splash launch, every setting equals it, fidelity is 98% against Splash. The first design was withdrawn as a restatement of Splash's techniques. The design is split into tasks.

## Next step

The six design tasks. The device facts are recorded when the device is free.
