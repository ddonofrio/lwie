# Write the Qwen4 recurrent step in less code

[Issue #160](https://github.com/ddonofrio/lwie/issues/160) found that a change of kernel costs time, and that less code on the path that runs is what is left to try. [QWEN4-70](../investigations/qwen4-70.md) will have the times.

## Decisions

- **One source, one macro.** `SHORT_CODE` replaces the first three parts of the kernel by loops. The norm of the outputs, the plan, the tape and the state in memory stay.
- **The bits stay.** Sums keep their order and their fused operations, so no limit or check changes.
- **The number of SIMD groups is a separate choice**, because issue #161 times 16.
- **It is off.** `Engine::exchange_recurrent` puts it into an engine for the timing.

## Validation and open work

Its tests pass in the emulator, which proves results and not times. No device has run it.
