# QWEN4-27 · Find what waits between dependent dispatches cost

**Status.** Rejected · **Stage.** Device test · **Scope.** Routed and shared experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels · **Opened.** 2026-12-24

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
| Measurement | The [protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md#where-the-opening-is) |
| Decision | The number of dependent dispatches that a block of LWIE may have, for [#54](https://github.com/ddonofrio/lwie/issues/54) |

## Evidence

- [Device program](../../modules/apple-m5-pro/qwen4/compute/tests/expert_pass_metal.swift), mode `compare`, arms `little dispatches` and `free`
- [Results](../../modules/apple-m5-pro/qwen4/expert-pass.md#where-the-opening-is), two runs of 12 rounds. Raw logs stay on the maintainer's Mac, in `.build/qwen4-expert-evidence`

## History

- 2026-12-24 · Opened with the record written before the run.
- 2026-12-24 · Rejected. 640 extra dispatches cost 0.66 to 0.75 ms, 1.0 to 1.2 µs each, under the falsifier of 1 ms. The number of dispatches explains about 1 of the 4 ms. The waits of the heavy passes cost more: without them the pass saves 1.3 ms at 8 rows, about 16 µs for each of 80 waits.

## Next step

Explain the other 3 ms with a profile of LWIE's own cycle. Reopen if small dispatches between other kernels cost more than here.
