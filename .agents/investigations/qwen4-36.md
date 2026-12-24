# QWEN4-36 · Can the device run the expert step without waiting for the host?

**Status.** Open · **Stage.** Prototype · **Scope.** Expert step of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro with 24 GiB, 40 blocks as a chain without the rest of the model · **Opened.** 2026-12-24

## Reason

[Issue #84](https://github.com/ddonofrio/lwie/issues/84), from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). The expert passes are the largest cost of a Splash cycle, and its kernel alone is as fast as LWIE's. So the opening is around the kernel.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash's expert passes take 4.3 ms in a plain cycle and 11.9 ms in one of 8 rows ([pull request #72](https://github.com/ddonofrio/lwie/pull/72)). LWIE's kernels alone take 2.4 and 8.2 to 8.3 ms ([the expert pass](../../modules/apple-m5-pro/qwen4/expert-pass.md)) |
| Mechanism | A buffer that waits for an event of the host starts 106 to 170 µs late (Splash, `docs/internals.md:2622-2633` at `4250b866`). A kernel that waits on a memory cell sees the host's write within 2 µs (`runtime/metal/kernels/host_step.metal:16-19`). With that, a block that misses nothing needs no host at all. Competing explanation: the waits between dependent dispatches remain and cost most of the opening |
| Prediction | With every expert in memory, `Spin` stays within 10% of the passes alone and `HostStep` adds at least 40 × 0.1 ms. With misses, `Spin` saves about one handoff for each block that waits |
| Limit of the gain | The passes alone, over the same routes |
| Control | `HostStep`, which is what Splash does. The first arm repeated |
| Inputs | The shared experts and routed experts of the real file, and the routes recorded for [QWEN4-15](qwen4-15.md). A synthetic router gives each row its recorded experts, at the size of the real one |
| Invariants | The chosen experts equal those of the scalar reference, but for scores that tie. Weights within 1e-5. The root mean square of the outputs' error within 5e-3, the limit of the expert pass, with each row over its own size. A value off by more than ten times that has to stay within what rounding can do to its own terms |
| Falsifier | `Spin` is not shorter than `HostStep` at the misses of 8,866 slots, or a device test of its memory scope fails |
| Measurement | From the start of the first command to the end of the last, and in it the time without a command. Resident: 1, 2, 4 and 8 rows, 12 rounds in mirrored order, the median of three passes for each arm. Missing: 6,614 and 8,866 slots at 1 and 4 rows, 240 tokens of the last sequence, each arm twice in mirrored order from the same store |
| Also report | The passes inside the step beside the kernels alone, 2.4, 3.9, 5.7 and 8.2 to 8.3 ms at 1, 2, 4 and 8 rows. Splash's 8-row cycle has 1.8 to 3 ms around its passes without an explanation, so a rest of that kind here is a finding |
| Decision | The mechanism with the shorter step at the plan's misses. A difference counts if its median exceeds five times that of the repeated arm |

The arms beside the two mechanisms:

| Arm | Question |
| --- | --- |
| Choice and sum apart | Does it pay to run the choice of the experts and the sum inside the dispatches before them? |
| The passes over one buffer | What does the store's address for each 32 slots cost? The expert pass was timed over one buffer |
| Converts later | Is it faster when the threadgroups of a missing expert multiply with the bytes as the file has them, and others rearrange it beside down? By default they rearrange it before their products |
| The host converts | Is a missing expert ready earlier when the threads that read it also rearrange it? Refused with `Spin`, see the history |
| Two passes | What does one dispatch for both products gain inside the step? [Issue #52](https://github.com/ddonofrio/lwie/issues/52) measured 0.1 to 0.3 ms for it alone, with every expert in memory |
| Always chained | Does it also gain in a block that misses experts? By default only blocks without misses take it |
| Nothing converts | How much can any other conversion gain? Its outputs are wrong, so it is a limit and no candidate. Refused with `Spin` for the same reason |

Alone on the device, the order of the file with the conversion beside down was the cheapest way to handle a miss ([QWEN4-25](qwen4-25.md)). This chain has to show whether that holds when the bytes arrive while the kernel runs.

## Evidence

- Code: [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/expert_step.metal) and [the host's part](../../modules/apple-m5-pro/qwen4/compute/src/expert_step/device.rs)
- Tests: [the step against the reference](../../modules/apple-m5-pro/qwen4/compute/tests/expert_step.rs), and [the check on rows of the real model](../../modules/apple-m5-pro/qwen4/compute/examples/stage_check/checks/expert_step.rs)
- [The timing program](../../modules/apple-m5-pro/qwen4/compute/examples/expert_step_time/run.rs)
- Guide: [the expert step](../../modules/apple-m5-pro/qwen4/expert-store.md#the-expert-step)
- **Agreement with the reference**, first 4,096 tokens of `code-1`, all 40 blocks, one block at a time in passes of 1 to 16 rows, store of 1,024 slots, `Spin` with the default options, commit `e2a38f7`:

| Output | Largest root mean square | Limit | Largest error |
| --- | --- | --- | --- |
| Expert weights | 3.8e-7 | 1e-5 | 2.2e-6 |
| Output of the experts | 2.7e-3, block 36 | 5e-3 | 9.5e-2, block 6, within what rounding can do to its terms |

  Two rows of 163,840 had two experts in each other's place, with scores that differ by at most 1e-6. The sets are the same. On the built-in prompt of 29 tokens `HostStep` and the guesses pass too. `Later` and `Always` ran only in the device test, not on rows of the real model.
- **Missing.** Every time.

## History

- 2026-12-24 · Opened with the kernels, their tests and the protocol. The kernel source ran as C++ on a CPU, with coroutines for the lanes, for one block at 1 to 16 rows. Choices, record, table and slots were exact, the weights within 2.0e-6 and the streams within 1.8e-3. That run has neither the matrix units nor a second processor that writes, so it says nothing about `Spin`.
- 2026-12-24 · The route can also write guesses for reading ahead ([issue #107](https://github.com/ddonofrio/lwie/issues/107)). A macro leaves them out of the kernels of every arm here. In the emulation they matched the scalar scores at 1 to 16 rows.
- 2026-12-24 · Two results of [issue #52](https://github.com/ddonofrio/lwie/issues/52) went in before the first run. The shared expert goes first at every number of rows. A missing expert runs in the order of the file and is converted beside down, which the emulation passes at 1 to 16 rows. A block that misses more than 8 still converts first, because the staging memory has 8 rooms.
- 2026-12-24 · The first run of [QWEN4-31](qwen4-31.md) on a Mac failed where terms cancel, on a bound of ten times the mean limit without a reason behind it. The check here had the same one. It now bounds such a value by the sizes of its terms, before its own first run.
- 2026-12-24 · Added the chained pass of issue #52. Alone and with every expert in memory it took 2.30 to 8.14 ms at 1 to 8 rows, against 2.49 to 8.45 in two dispatches. It is the default for blocks that miss nothing. In the emulation it passes at 1 to 16 rows with up to 35 misses, whether the threadgroups of down start before or after those of gate and up.
- 2026-12-24 · First runs on the Mac mini. `coherent(system)` compiles only if `#pragma METAL internals : enable` stands after the includes of the tensor headers. The load test then found that a running kernel sees the cell and still reads old bytes through a plain pointer: 98.6% to 99.99% of the vectors were wrong. Through the memory scope of the cell all were right. So every read of the staging memory takes that scope, and the host cannot convert into slots under `Spin`.
- 2026-12-24 · `Spin` passes its load test, and every arm that it allows agrees with the reference at 1 to 16 rows on blocks 0 and 39. The test also found that a pass lost in an early block went unnoticed when each block has its own scratch. The host now looks at the reads of the block before.

## Next step

The device tests, the check on 4,096 rows of the real model, and then the timing.
