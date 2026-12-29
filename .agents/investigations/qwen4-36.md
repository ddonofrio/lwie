# QWEN4-36 · Can the device run the expert step without waiting for the host?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Expert step of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro with 24 GiB, 40 blocks as a chain without the rest of the model · **Opened.** 2026-12-24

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
| One scratch | Does it help when all blocks share the memory between their dispatches? The passes alone need one for each block |
| Two passes | What does one dispatch for both products gain inside the step? [Issue #52](https://github.com/ddonofrio/lwie/issues/52) measured 0.1 to 0.3 ms for it alone, with every expert in memory |
| Always chained | Does it also gain in a block that misses experts? By default only blocks without misses take it |
| Converts later | Is it faster when the threadgroups of a missing expert multiply with the bytes as the file has them, and others rearrange it beside down? Alone on the device it was the cheapest way ([QWEN4-25](qwen4-25.md)). By default they rearrange it before their products |

## Results

On 2026-12-24, milliseconds of 40 blocks on the Mac mini with macOS 27.2.1, Splash and `lwied` stopped.

**The device can do it.** `Spin` was faster than `HostStep` in every case, and the device was never without a command. The choice is `Spin`.

Every expert in memory, medians of 8 rounds, commit `e9c28b0`:

| Rows | Routed experts in a block | `Spin` | Passes alone | `HostStep` | Two passes | Always chained | One scratch |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.0 | 3.48 | 2.80 | 9.48 | 3.73 | 3.45 | 3.43 |
| 2 | 14.5 | 5.28 | 4.45 | 7.98 | 5.56 | 5.24 | 5.31 |
| 4 | 21.9 | 7.33 | 6.51 | 10.33 | 7.72 | 7.31 | 7.31 |
| 8 | 34.1 | 11.00 | 9.87 | 15.84 | 11.55 | 11.06 | 10.99 |

The repeated arm differs by at most 0.05 ms in the median. `HostStep` varies much more between rounds, by up to 117 ms. One buffer, the choice and sum apart, always chaining and one scratch made no difference that counts.

Experts missing, medians of the two visits of each arm. The first three lines are of commit `18e0188`, with 160 tokens, before the shorter choice of the experts below. The last two are of `57b08fd`, with 240 tokens, where always chaining used the file's order.

| Slots | Rows | Reads in a pass | `Spin` | Always chained | Two passes | `HostStep` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,866 | 1 | 1.4 | 4.09 / 4.12 | 4.16 / 4.17 | 4.33 / 4.32 | |
| 8,866 | 4 | 5.8 | 9.82 / 9.85 | 10.19 / 10.15 | 9.94 / 10.03 | |
| 8,866 | 8 | 11.6 | 16.43 / 16.29 | 16.09 / 15.93 | 16.39 / 16.53 | |
| 6,614 | 4 | 22.3 | 14.49 / 14.51 | 15.22 / 15.39 | 14.76 / 15.08 | 23.28 / 22.53 |
| 6,614 | 8 | 44.3 | 23.58 / 24.04 | 25.63 / 25.77 | 23.76 / 23.91 | 33.78 / 39.80 |

With 8,866 slots `HostStep` took 9.37 and 7.36 ms at 1 row and 14.03 and 14.71 at 4, where `Spin` took 4.12 and 4.09, and 9.46 and 9.58, at `23a603a`. At `e9c28b0`, `Spin` takes 4.01 and 3.99 ms at 1 row and 9.44 and 9.45 at 4.

- **Chaining loses with many misses.** With 6,614 slots, always chaining and converting first cost 1.2 ms at 4 rows and 2.9 at 8 in the means of `18e0188`. With 8,866 slots at 8 rows it led by 0.35 ms in the medians and 0.1 in the means, of 20 passes. Four visits of each arm in mirrored order at `14b8d30` did not repeat that lead in the means, so the default stays:

| Rows, 8,866 slots | Passes in a visit | Default, mean | Always chained, mean | Default, median | Always chained, median |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 60 | 9.68 | 9.87 | 9.40 | 9.55 |
| 8 | 30 | 15.28 | 15.27 | 15.44 | 15.26 |
| 16 | 15 | 23.67 | 24.08 | 23.08 | 23.20 |

  Each figure is the average of the four visits. At 4 and 16 rows every visit of the default has the smaller mean.
- **A read takes 0.50 ms at 1 row and 0.53 at 4** (`fff53e1`), 8,866 slots, the read time of the store over its reads. In the check on 4,096 rows it is 0.17 ms. Nobody has looked for the reason.
- **Converting later gains nothing here.** It stayed within the difference between the two visits of an arm.
- **The choice of the experts was the largest cost around the passes.** Running it twice added 0.44 ms at 1 row and 0.97 at 8. It now chooses for up to four rows in each step and places the experts of all rows at once. The route went from 0.84, 1.04, 1.23 and 1.82 ms to 0.67, 0.79, 0.92 and 1.19 at 1, 2, 4 and 8 rows.
- **The sum into the streams** costs 0.06 ms at 1 row and 0.63 at 8.

**Against the predictions.** `Spin` is not within 10% of the passes alone: the route adds 12% to 24%. `HostStep` adds at least 4 ms at 1 and 8 rows, and 2.5 to 2.8 at 2 and 4.

**Against the kernels alone.** Issue #52 measured 2.33, 3.83, 5.60 and 8.13 ms, and the passes here take 2.80, 4.45, 6.51 and 9.87. Those runs had 13, 19 and 28 routed experts at 2, 4 and 8 rows. Scaled to the experts here, their times would be about 4.2, 6.4 and 9.8 ms, so little is left to explain from 2 rows. At one row the experts are as many, and about 0.4 ms has no explanation.

**Against Splash.** Its profile gives 4.3 ms for the expert passes of a plain cycle and 11.9 for one of 8 rows. The step takes 3.48 and 11.00 ms with every expert in memory. The two come from different programs and routes, so this is no paired comparison.

**A row has the same bits whether its experts were in memory or not.** This holds in every form that converts a missing expert before its products, and those are the ones that stay. The first kernels did not do that: the chained and the two-pass kernels summed in another order, and so did the products over the file's order. A seeded request depends on it, because the store differs from run to run.

## Evidence

- Code: [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/expert_step.metal) and [the host's part](../../modules/apple-m5-pro/qwen4/compute/src/expert_step/device.rs)
- Tests: [the step against the reference](../../modules/apple-m5-pro/qwen4/compute/tests/expert_step.rs), and [the check on rows of the real model](../../modules/apple-m5-pro/qwen4/compute/examples/stage_check/checks/expert_step.rs)
- [The timing program](../../modules/apple-m5-pro/qwen4/compute/examples/expert_step_time/run.rs)
- Guide: [the expert step](../../modules/apple-m5-pro/qwen4/expert-store.md#the-expert-step)
- **Agreement with the reference**, first 4,096 tokens of `code-1`, all 40 blocks, one block at a time in passes of 1 to 16 rows, store of 1,024 slots, `Spin` with the default options, commits `e2a38f7` and `14b8d30`, with the same figures:

| Output | Largest root mean square | Limit | Largest error |
| --- | --- | --- | --- |
| Expert weights | 3.8e-7 | 1e-5 | 2.2e-6 |
| Output of the experts | 2.7e-3, block 36 | 5e-3 | 9.5e-2, block 6, within what rounding can do to its terms |

  The share of 1.00 that the check prints for blocks 35, 37 and 39 says nothing about the margin. A value whose error is at most ten times the limit of the mean gets that figure as its bound, so among many rows the largest comes close to it. Only errors above it are held against what rounding can do.

  Two rows of 163,840 had two experts in each other's place, with scores that differ by at most 1e-6. The sets are the same. On the built-in prompt of 29 tokens `HostStep` and the guesses pass too. `Later` and `Always` ran only in the device test, not on rows of the real model.
- **Device test**, `Spin` and `HostStep`, all forms, 1 to 16 rows, passes at commit `14b8d30`, also with the Metal debug layer. `HostStep` passes there on 29 rows.
- **On GitHub's virtual Mac** the device test hung. The arms before passed there, `Spin` and `Resident` among them, and it stopped in the first pass of `Always` with `HostStep`, at 1 row. The engine test of issue #87 ended there with a GPU hang under the default options. Every wait in the kernels has a bound, and the Mac mini never hung. [Issue #143](https://github.com/ddonofrio/lwie/issues/143) found the cause: **an Apple M1 hangs in a kernel that reads or writes BF16 in `coherent(device)` memory**, where the chained kernels keep the hidden rows between the two products. The waits have no part in it.

  | Kernel alone, 4,096 threads | `ushort` | `half` | `bfloat` |
  | --- | --- | --- | --- |
  | writes, `coherent(device)` | right | right | hangs |
  | reads four values, `coherent(device)` | right | right | hangs |
  | writes or reads, plain `device` | not run | not run | right |

  Reading the same `bfloat` memory as `uint2` works too. In the step, counters that the kernels write showed that every wait between threadgroups ended and that those of down stopped inside their product. No earlier arm had given the chained kernels any work: in each pass both blocks had missed experts. The Mac is a virtual machine on an M1 (`VirtualMac2,1`), so whether a real M1 hangs too was not tried. Runs 51680550960, 51682480940 and 51688607713.

  Every device but the M5 Pro now shares those rows as `ushort` with the same bits, and takes `Spin` and chained passes as the M5 Pro does. The M1 also rounded the chained passes and the two apart in fast math, so the bits of a row told whether its experts had been in the store (run 51695193569). In safe math without fused products they agree, so other devices compile the step that way. With both changes the whole device test passes on GitHub's Mac (run 51696184542). The other chips' speed was not measured. The M5 Pro keeps its kernels: after the preprocessor, only names of types differ.
- **Not repeated at `14b8d30`:** the table with every expert in memory, 6,614 slots, and the guesses, which passed at `18e0188`.

## History

- 2026-12-24 · Opened with the kernels, their tests and the protocol. The kernel source ran as C++ on a CPU, with coroutines for the lanes, for one block at 1 to 16 rows. Choices, record, table and slots were exact, the weights within 2.0e-6 and the streams within 1.8e-3. That run has neither the matrix units nor a second processor that writes, so it says nothing about `Spin`.
- 2026-12-24 · The route can also write guesses for reading ahead ([issue #107](https://github.com/ddonofrio/lwie/issues/107)). A macro leaves them out of the kernels of every arm here. In the emulation they matched the scalar scores at 1 to 16 rows.
- 2026-12-24 · Two results of [issue #52](https://github.com/ddonofrio/lwie/issues/52) went in before the first run. The shared expert goes first at every number of rows. A missing expert runs in the order of the file and is converted beside down, which the emulation passes at 1 to 16 rows. A block that misses more than 8 still converts first, because the staging memory has 8 rooms.
- 2026-12-24 · The first run of [QWEN4-31](qwen4-31.md) on a Mac failed where terms cancel, on a bound of ten times the mean limit without a reason behind it. The check here had the same one. It now bounds such a value by the sizes of its terms, before its own first run.
- 2026-12-24 · Added the chained pass of issue #52. Alone and with every expert in memory it took 2.30 to 8.14 ms at 1 to 8 rows, against 2.49 to 8.45 in two dispatches. It is the default for blocks that miss nothing. In the emulation it passes at 1 to 16 rows with up to 35 misses, whether the threadgroups of down start before or after those of gate and up.
- 2026-12-24 · First runs on the Mac mini. `coherent(system)` compiles only if `#pragma METAL internals : enable` stands after the includes of the tensor headers. The load test then found that a running kernel sees the cell and still reads old bytes through a plain pointer: 98.6% to 99.99% of the vectors were wrong. Through the memory scope of the cell all were right. So every read of the staging memory takes that scope, and the host cannot convert into slots under `Spin`.
- 2026-12-24 · `Spin` passes its load test, and every arm that it allows agrees with the reference at 1 to 16 rows on blocks 0 and 39. The test also found that a pass lost in an early block went unnoticed when each block has its own scratch. The host now looks at the reads of the block before.

- 2026-12-24 · Timed. Always chaining was tried as the default and lost with many misses. A pass over the file's order was the default before and changed the bits of a row, so it stays an option.
- 2026-12-24 · The host as converter is removed. The slots would need the slower memory scope in every kernel that reads them. A conversion on the device takes about 13 µs an expert in QWEN4-25's runs, against 0.6 ms for the read, so little could be won.

- 2026-12-25 · The hang on GitHub's Mac has a cause and a fix (issue #143): BF16 in coherent memory. Other chips also compile the step in safe math, for equal bits. The rule that gave the waiting and chained kernels to the M5 Pro only is gone.
- 2026-12-29 · `Chaining::Always` left the code after [an independent review](https://github.com/ddonofrio/lwie/issues/84#issuecomment-8190713987). It costs 5% at 4 rows with 6,614 slots, and its one lead, 0.35 ms at 8 rows with 8,866 slots, did not repeat. `Conversion::Later` left with it. Its bits of a row depend on what the store holds, so it can never be on, and its time was never recorded beyond "within the two visits of an arm". The kernel of down binds four buffers less without it. [The last commit that has them](https://github.com/ddonofrio/lwie/tree/95430c05/modules/apple-m5-pro/qwen4/compute/src/expert_step).
- 2026-12-29 · The review [withdrew its verdict on `Chaining::Always`](https://github.com/ddonofrio/lwie/issues/84#issuecomment-8192455956). At 8 rows with 8,866 slots its medians led in two runs, 15.26 against 15.44 ms in the second, and a small lead counts. Its removal waits for whole passes of 5 to 8 rows that miss experts.
- 2026-12-29 · The guesses of the route left the code. Nothing in `main` read them outside their check. In the counts of issue #107 a guess of the next block's experts costs 13 to 22 wrong reads for each right one in long contexts. [An independent review](https://github.com/ddonofrio/lwie/issues/107#issuecomment-8190712125) names the one case to time first: a reply after one of another kind. [The last commit that has them](https://github.com/ddonofrio/lwie/tree/95430c05/modules/apple-m5-pro/qwen4/compute/src/expert_step).

## Next step

[QWEN4-56](qwen4-56.md) shortens what a further row costs in the route and in the sum. [Issue #87](https://github.com/ddonofrio/lwie/issues/87) times the step inside a whole pass, and [issue #116](https://github.com/ddonofrio/lwie/issues/116) looks at the waits that remain.
