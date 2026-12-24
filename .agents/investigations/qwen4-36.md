# QWEN4-36 · Can the device run the expert step without waiting for the host?

**Status.** Open · **Stage.** Prototype · **Scope.** Expert step of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro with 24 GiB, 40 blocks as a chain without the rest of the model · **Opened.** 2026-12-24

## Reason

[Issue #84](https://github.com/ddonofrio/lwie/issues/84), from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). The expert passes are the largest cost of a Splash cycle, and its kernel alone is as fast as LWIE's. So the opening is around the kernel.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash's expert passes take 4.3 ms in a plain cycle and 11.9 ms in one of 8 rows ([pull request #72](https://github.com/ddonofrio/lwie/pull/72)). LWIE's kernels alone take 2.46 and 8.72 ms ([the expert pass](../../modules/apple-m5-pro/qwen4/expert-pass.md)) |
| Mechanism | A buffer that waits for an event of the host starts 106 to 170 µs late (Splash, `docs/internals.md:2622-2633` at `4250b866`). A kernel that waits on a memory cell sees the host's write within 2 µs (`runtime/metal/kernels/host_step.metal:16-19`). With that, a block that misses nothing needs no host at all. Competing explanation: the waits between dependent dispatches remain and cost most of the opening |
| Prediction | With every expert in memory, `Spin` stays within 10% of the passes alone and `HostStep` adds at least 40 × 0.1 ms. With misses, `Spin` saves about one handoff for each block that waits |
| Limit of the gain | The passes alone, over the same routes |
| Control | `HostStep`, which is what Splash does. The first arm repeated |
| Inputs | The shared experts and routed experts of the real file, and the routes recorded for [QWEN4-15](qwen4-15.md). A synthetic router gives each row its recorded experts, at the size of the real one |
| Invariants | The chosen experts equal those of the scalar reference, but for scores that tie. Weights within 1e-5. The root mean square of the outputs' error within 5e-3, the limit of the expert pass |
| Falsifier | `Spin` is not shorter than `HostStep` at the misses of 9,026 slots, or a device test of its memory scope fails |
| Measurement | From the start of the first command to the end of the last, and in it the time without a command. Resident: 1, 2, 4 and 8 rows, 12 rounds in mirrored order, the median of three passes for each arm. Missing: 6,614 and 9,026 slots at 1 and 4 rows, 240 tokens of the last sequence, each arm twice in mirrored order from the same store |
| Decision | The mechanism with the shorter step at the plan's misses. A difference counts if its median exceeds five times that of the repeated arm |

The arms beside the two mechanisms:

| Arm | Question |
| --- | --- |
| Choice and sum apart | Does it pay to run the choice of the experts and the sum inside the dispatches before them? |
| The passes over one buffer | What does the store's address for each 32 slots cost? The expert pass was timed over one buffer |
| The host converts | Is a missing expert ready earlier when the threads that read it also rearrange it? |
| Nothing converts | How much can any other conversion gain? Its outputs are wrong, so it is a limit and no candidate |

The issue also names a pass that reads a new expert in the order of the file and converts it after the cycle. It is not built. `Nothing converts` leaves out all of its conversion and keeps the faster kernel, so it bounds what that way can gain. If the bound exceeds the noise, that way is built next.

## Evidence

- Code: [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/expert_step.metal) and [the host's part](../../modules/apple-m5-pro/qwen4/compute/src/expert_step/device.rs)
- Tests: [the step against the reference](../../modules/apple-m5-pro/qwen4/compute/tests/expert_step.rs), and [the check on rows of the real model](../../modules/apple-m5-pro/qwen4/compute/examples/stage_check/checks/expert_step.rs)
- [The timing program](../../modules/apple-m5-pro/qwen4/compute/examples/expert_step_time/run.rs)
- Guide: [the expert step](../../modules/apple-m5-pro/qwen4/expert-store.md#the-expert-step)
- **Missing.** Every run on Metal, the check on the real model and every time.

## History

- 2026-12-24 · Opened with the kernels, their tests and the protocol. The kernel source ran as C++ on a CPU, with coroutines for the lanes, for one block at 1 to 16 rows. Choices, record, table and slots were exact, the weights within 2.0e-6 and the streams within 1.8e-3. That run has neither the matrix units nor a second processor that writes, so it says nothing about `Spin`.
- 2026-12-24 · The route can also write guesses for reading ahead ([issue #107](https://github.com/ddonofrio/lwie/issues/107)). A macro leaves them out of the kernels of every arm here. In the emulation they matched the scalar scores at 1 to 16 rows.

## Next step

The device tests, the check on 4,096 rows of the real model, and then the timing.
