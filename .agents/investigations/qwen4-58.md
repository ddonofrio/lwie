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

## Results

On 2026-12-24 on the Mac mini, macOS 27.2.1, commit `533521d`. Splash and `lwied` were stopped. Swap did not grow. Milliseconds, the range of the medians of the rounds. Each arm had 100 steps and 100 passes of eight rows in a round.

| | 8,866 experts, set on the queue | Off the queue | 4,400 experts, set on the queue | Off the queue |
| --- | ---: | ---: | ---: | ---: |
| Process memory | 17.9 GB | 17.9 GB | 10.3 GB | 10.3 GB |
| Step served by the host | 22.70 to 28.74 | **18.13 to 18.21** | 16.63 to 16.88 | 16.61 to 17.22 |
| The same, mean | 25.3 to 39.3 | 18.6 to 18.8 | 17.2 to 17.4 | 16.9 to 17.6 |
| Eight rows, served by the host | 33.7 to 37.2 | 24.6 to 25.3 | 29.3 to 29.5 | 28.2 |
| Usual step | **12.75 to 12.80** | 12.82 to 12.86 | 14.66 to 14.83 | 14.67 to 14.74 |
| Usual pass of eight rows | 23.18 to 23.51 | 23.22 to 23.32 | 27.3 to 27.5 | 27.5 to 27.6 |
| First step after a pause of 1 s | 130, 131 | 41, 49 | 27 | 27 |
| First step after a pause of 60 s | 131, 143 | 135, 140 | | |

- **The set on the queue is the main cause.** With it, a command that the host commits right behind another often starts late: 0.28 to 0.61 ms in the mean, and 0.001 in the median. So a few commands wait for milliseconds. Without the set the mean is 0.002.
- **It depends on the bytes.** At 10.3 GB the two forms are level. That run also reads many experts, so its times do not compare with those of the full store.
- **What stays is the handoff**, 0.12 ms for each block, as Splash's documentation says.
- **The usual step does not gain.** Without the set it takes 0.05 to 0.07 ms more in every round, because each command names the buffers of the store. The prediction of a gain at its start was wrong.
- **The first step after a pause takes 130 to 143 ms**, which no plan had. Splash asks for residency every 500 ms, because one request holds the memory for about two seconds only (`runtime/metal/Residency.hpp` at `4250b866`, the comment of the class). LWIE asked once, when it allocated a buffer. A request that comes after a pause would pay this before its first token.

## Evidence

- Code: [the device layer](../../modules/apple-m5-pro/qwen4/compute/src/metal/mod.rs), `Device::attach`, and [the program](../../modules/apple-m5-pro/qwen4/compute/examples/plain_step/handoffs.rs)
- [How to run it](../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#run-the-plain-step)
- Raw output on the Mac mini: `~/lwie-handoffs-results`
- **Missing.** The same arms with a thread that keeps the memory resident.

## History

- 2026-12-24 · Opened. The form without the set and the program are written, and pass their tests in the Linux emulation, which has no residency of its own.

- 2026-12-24 · Measured. The falsifier is not met: 5.4 ms a step stay without a command, not 15. The decision needs one more run, because the usual step loses 0.05 ms. A thread that asks for residency every 500 ms is written. It should take the wait after a pause to about 15 ms, and it may remove the late commands with the set on the queue. Then the usual step could keep its form.

## Next step

`plain_step handoffs` again, about 11 minutes: each form with that thread and without it, and pauses of 1 and 20 seconds.
