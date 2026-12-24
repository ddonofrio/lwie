# QWEN4-58 · Does the residency set on the queue delay every command?

**Status.** Open · **Stage.** Prototype · **Scope.** Commands of a plain step of Qwen4-35B-A3B on Apple M5 Pro · **Opened.** 2026-12-24

## Reason

[Issue #136](https://github.com/ddonofrio/lwie/issues/136). A plain step in which the host serves every block took 35 to 38 ms, against 12.8 without the host ([QWEN4-39](qwen4-39.md)). The device had no command for 22 to 25 of them.

## Explanation

| Field | Record |
| --- | --- |
| Observation | About 0.57 ms without a command for each of 40 blocks. The dispatches themselves are not slower. The expert step alone lost about 0.15 ms a block ([QWEN4-36](qwen4-36.md)) |
| Mechanism | LWIE puts the residency set of all its buffers, about 17 GB, on the command queue. Splash keeps its set off the queue, because Metal makes such a set resident before every command starts, and reports a wait that grows with its bytes (`docs/internals.md:2637-2655` and `2674-2677` at `4250b866`) |
| Competing explanation | The wake-up of an idle device, which Splash avoids with a kernel that spins (`docs/internals.md:2611-2622`), or a late notice of the event to the host |
| Prediction | Without the set on the queue the step with the host takes 17 to 20 ms: 12.8 and a handoff of 0.11 to 0.17 ms for each block. The usual step gains up to 0.3 ms at its start |
| Control | The set on the queue, twice in each round |
| Inputs | 100 steps after 850 tokens of a code text, the last four tokens repeated, no expert missing, then 100 passes of eight rows. Stores of 8,866 and about 4,400 experts |
| Invariants | The same kernels, dispatches and outputs. The set still asks for residency, so the memory stays wired |
| Falsifier | The time without a command stays above 15 ms with no set on the queue |
| Measurement | `plain_step handoffs`: for each command, the end of the one before, the commit, Metal's scheduling and the start on the device. Swap, compressed and process memory after every reading, and the first steps after a pause of 60 seconds |
| Decision | No set on the queue by default if that shortens the step with the host, does not lengthen the usual step, and swap stays level |

## Evidence

- Code: [the device layer](../../modules/apple-m5-pro/qwen4/compute/src/metal/mod.rs), `Device::attach`, and [the program](../../modules/apple-m5-pro/qwen4/compute/examples/plain_step/handoffs.rs)
- [How to run it](../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#run-the-plain-step)
- **Missing.** Every run on the Mac mini.

## History

- 2026-12-24 · Opened. The form without the set and the program are written, and pass their tests in the Linux emulation, which has no residency of its own.

## Next step

A turn on the Mac mini, about 20 minutes for both stores.
