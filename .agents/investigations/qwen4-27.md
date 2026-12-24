# QWEN4-27 · Find what waits between dependent dispatches cost

**Status.** Open · **Stage.** Prototype · **Scope.** Routed and shared experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels · **Opened.** 2026-12-24

## Reason

[Issue #52](https://github.com/ddonofrio/lwie/issues/52), part of [#41](https://github.com/ddonofrio/lwie/issues/41). [Splash's profile](https://github.com/ddonofrio/lwie/pull/72) puts 11.9 ms of an 8-row cycle in the expert passes, with every expert resident. Its kernel alone needs near 8 ms for those bytes. Waits between dependent dispatches are the suspected cause of the rest, and an engine is designed differently if they are.

## Explanation

| Field | Record |
| --- | --- |
| Observation | About 4 ms of a cycle are outside the kernel, the SSD reads and the repack |
| Mechanism | A dependent dispatch starts when the last threadgroup of the one before has ended, so the cores idle for its tail and for the start |
| Competing explanation | Other kernels of the block evict the experts' inputs, or the profile's subtraction gives the experts time that belongs to others |
| Prediction | Each dependent dispatch costs 2 to 10 µs. With about 850 dispatches in the trunk, 4 ms need about 5 µs each |
| Control | The same pass without extra dispatches, and without waits between blocks |
| Inputs | Those of [QWEN4-26](qwen4-26.md), with 1, 4 and 16 extra dispatches in a block that do almost nothing |
| Invariants | The outputs stay the same |
| Falsifier | 16 extra dispatches in each of 40 blocks cost less than 1 ms |
| Measurement | The [protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md#next-measurements) |
| Decision | The number of dependent dispatches that a block of LWIE may have, for [#54](https://github.com/ddonofrio/lwie/issues/54) |

## Evidence

- [Device program](../../modules/apple-m5-pro/qwen4/compute/tests/expert_pass_metal.swift), mode `compare`, arms `little dispatches` and `free`
- **Missing.** The run on the M5 Pro

## History

- 2026-12-24 · Opened with the record written before the run.

## Next step

Run `compare` on the M5 Pro.
