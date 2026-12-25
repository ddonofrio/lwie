# QWEN4-56 · Do the route and the sum of the expert step cost less when threadgroups share the rows?

**Status.** Confirmed · **Stage.** Product · **Scope.** Expert step of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro with 24 GiB, 40 blocks as a chain without the rest of the model · **Opened.** 2026-12-24

## Reason

[Issue #130](https://github.com/ddonofrio/lwie/issues/130): the cost of a further row decides the rate, because a cycle checks 3.5 to 4.6 rows. The route and the sum read nothing more for a further row, and still take longer.

## Explanation

| Field | Record |
| --- | --- |
| Observation | From 1 to 8 rows the route goes from 0.67 to 1.19 ms and the sum from 0.06 to 0.63 ([QWEN4-36](qwen4-36.md)) |
| Mechanism | One threadgroup does the work of all rows after the others have ended, and the next dispatch waits for it. In the router product, each output needs a reduction for each row |
| Prediction | At 8 rows, adding each row alone takes 0.3 to 0.5 ms off the pass, and one reduction for four rows 0.1 to 0.3. At one row neither changes anything. Slices of the router lose, because each reads the 2 MB matrix of a block again |
| Limit of the gain | The rise itself: 0.52 ms for the route and 0.57 for the sum at 8 rows |
| Control | The present form, twice |
| Inputs | Those of QWEN4-36 |
| Invariants | Every arm gives the bits of the present form |
| Falsifier | At 4 and 8 rows no arm is ahead by more than the two visits of the control differ |
| Measurement | The whole pass. Every expert in memory: 1, 2, 4, 8 and 16 rows, 12 rounds in mirrored order, the median of three passes for each arm. With misses: 8,866 slots at 4 and 8 rows, each arm twice in mirrored order |
| Decision | A form is on where it shortens the pass, by number of rows. A difference counts if its median exceeds five times that of the repeated arm |

## Arms

`Sharing` in the options of the step chooses them. All but the plain row are on by default since the runs, and `Sharing::NONE` takes them off.

- **Each row alone.** The last threadgroup of down used to add every row into its streams. Now a threadgroup counts the experts of a row that have ended, and the one that brings the last adds the row. Rows end at different times, so the sums overlap with products that still run.
- **Four rows in one reduction.** The router product adds the 32 lanes of each output for four rows at once.
- **Slices.** The router product gets threadgroups of its own for each four rows, from five rows on.
- **More groups.** The router product had 16 threadgroups, one for each core, and a slow one may hold the whole block. That reason is a guess, and no run has shown it. With 64 in all each takes fewer experts. The first half of a mix gained from the same change ([QWEN4-32](qwen4-32.md)).
- **Plain row.** `Operands::output` lets a block write the output of a row as it is, and the dispatch that norms the streams for the next mix adds it, as Splash does. A chain can hold both forms. The thread of the mixes measured that cut on the dense part of the chain, with the shared expert in place of the step: Splash's cut wins at one row and from five on, and at 2 to 4 rows the products of the mix add ([QWEN4-32](qwen4-32.md)). The sum of the step costs more than that of the shared expert, so the runs time each norm with the whole next mix after the step.

The choice of the experts is left out. QWEN4-36 already shares it among the SIMD groups of a threadgroup.

## Results

Mac mini, 2026-12-24, one run of each program at 1987956 with the mixes of pull request 145 and these forms, recordings and routes of QWEN4-36. Swap stayed at 693 MB.

**Every expert in memory.** The step alone, in milliseconds of 40 blocks. The arms give the median of the paired difference against the former form.

| Rows | Experts in a block | Former form | Repeated | Each row alone | Four in one reduction | Slices | Each row and four in one | All three |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.0 | 3.490 | -0.000 | +0.031 | +0.012 | +0.009 | +0.035 | +0.019 |
| 2 | 13.7 | 5.169 | -0.005 | -0.023 | -0.006 | +0.003 | -0.027 | -0.007 |
| 4 | 21.1 | 7.307 | +0.012 | -0.095 | -0.004 | -0.020 | -0.093 | -0.089 |
| 8 | 32.9 | 10.805 | -0.007 | -0.308 | -0.001 | -0.361 | -0.239 | -0.559 |
| 16 | 48.6 | 16.957 | -0.050 | -0.663 | +0.023 | -0.960 | -0.700 | -1.682 |

- **All three together win from 4 rows on**, and in every round. At 4 rows the gain is that of the rows added alone. At 8 and 16 the slices bring the larger part.
- **At 1 and 2 rows no arm is ahead.** Passes of one and two rows now run kernels compiled with the former sum, and the other two forms do not touch their kernels.
- **One reduction for four rows gains nothing alone.** Slices without it were not timed, so its share in the last column is not known.

**Experts missing**, 8,866 slots, means of the two visits: each row alone takes 9.59 and 9.59 ms at 4 rows against 9.62 and 9.65, and 14.97 and 15.01 at 8 against 15.34 and 15.33. All three together were not timed there.

**The final kernels**, those of one and two rows compiled apart, on 2026-12-25 at c3dc12e, 24 rounds. Swap stayed at 653 MB. The differences are against the default.

| Rows | Default | Repeated | `Sharing::NONE` | Shorter choice |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.485 | +0.003 | +0.023 | +0.027 |
| 2 | 4.977 | -0.008 | -0.017 | -0.020 |
| 4 | 7.133 | -0.006 | +0.046 | -0.042 |
| 8 | 9.761 | +0.007 | +0.591 | +0.005 |
| 16 | 15.243 | -0.058 | +1.605 | -0.051 |

- **One and two rows lose nothing.** Both forms run the same kernels there but for the sum in the source, and no difference has a side in all rounds.
- **The shorter choice gains nothing clear.** It reads the slot table before the choice and writes the sizes of the passes beside the routes, with a fence and a serial step less. Single rounds go from 0.28 ms ahead to 0.28 behind. It is not in the code.
- **With experts missing** all three forms keep their gain. 8,866 slots, means of two visits in milliseconds:

| Rows | Reads in a pass | Default | `Sharing::NONE` | Gain |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 5.1 | 9.72, 9.55 | 9.68, 9.64 | 0.02 |
| 8 | 10.2 | 14.65, 14.68 | 15.28, 15.26 | 0.60 |
| 16 | 20.3 | 21.94, 21.89 | 23.74, 23.79 | 1.85 |

**Groups of the router product**, on 2026-12-25 at c3dc12e with that option, 24 rounds. Each slice has the number of the column, so 8 rows have twice as many in all and 16 rows four times. The differences are against 16.

| Rows | 16 a slice | Repeated | 32 a slice | 64 a slice |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.494 | +0.002 | +0.002 | -0.020 |
| 2 | 4.933 | +0.005 | -0.007 | -0.026 |
| 4 | 7.053 | +0.003 | -0.061 | -0.075 |
| 8 | 9.911 | -0.012 | -0.046 | +0.309 |
| 16 | 15.150 | -0.001 | +0.380 | +1.144 |

- **64 in all is the best or level at every number of rows**: 64 for up to four rows, 32 for each slice up to eight, and 16 beyond. More than 64 loses in every round. In this run the gain is clear at 4 rows only.
- **A second run at 28c05cb**, with 64 in all as the default: 16 a slice is 0.006, 0.039, 0.048 and 0.068 ms behind at 1, 2, 4 and 8 rows, and the repeated arm at most 0.003 off. So the gain at 2, 4 and 8 rows holds, and one row neither gains nor loses. The device test passed there with that default.
- `Sharing::NONE` was 0.007 and 0.032 ms behind the default at 1 and 2 rows in this run, so neither loses.
- Compiling the step took 369 ms in a new process before these forms, and 336 and 470 ms after them. The other forms took 296 to 330 before and 328 to 348 after. Later processes take 3 to 7 ms, because the system keeps the kernels.

**With the next mix after each block**, paired against the mix whose products add the norm:

| Rows | That form | Repeated | Each row alone | Normed before | Normed before, plain row | The same, each row alone | Scales before, plain row |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.496 | -0.004 | +0.020 | -0.014 | -0.022 | +0.001 | +0.036 |
| 2 | 6.235 | -0.015 | -0.022 | +0.086 | -0.027 | +0.021 | +0.046 |
| 4 | 8.626 | -0.009 | -0.109 | +0.052 | -0.095 | -0.106 | -0.094 |
| 8 | 12.265 | -0.050 | -0.294 | +0.003 | -0.360 | -0.328 | -0.289 |
| 16 | 18.559 | -0.026 | -0.775 | +0.020 | -0.522 | -0.861 | -0.587 |

- **A plain row gains because it shortens the sum of the step.** Once each row is added alone, it brings nothing clear up to 8 rows and about 0.09 ms at 16. So the step adds into the streams by default.

**Against the predictions.** Each row alone gains the 0.3 ms at 8 rows that was its lower end. One reduction for four rows misses its 0.1 to 0.3. Slices were expected to lose for reading the router again, and win from 8 rows on.

## Evidence

- Code: [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/expert_step.metal), [the options](../../modules/apple-m5-pro/qwen4/compute/src/expert_step/device.rs), [the timing program](../../modules/apple-m5-pro/qwen4/compute/examples/expert_step_time/run.rs), by default against `Sharing::NONE` and against each form alone, and with the next mix
- [The device test](../../modules/apple-m5-pro/qwen4/compute/tests/expert_step.rs) compares the bits of the default with those of `Sharing::NONE`. The final code passes it on the Mac mini (30 s), and the check of the real model on 29 rows, with a largest root mean square of 2.9e-3.
- The kernels ran as C++ on a CPU, one block at 1 to 16 rows, with and without misses, threadgroups in three orders at 8 rows and in one at the others. The streams have the bits of the present form in every case that ran both. That run says nothing about time.
- The device test notices a wrong shared expert: in the emulation it fails with the weight of that expert 1% too large, and passes with 0.1%, which is inside its bound for rounded rows.
- GitHub's virtual M1 once ended a command as a hang (run 51716813678), in the part of the device test that loses a pass on purpose. The host waited for the lost block to leave its rooms, and the next block waited for the host, until its kernels gave up. The host now sees that the next route has run, and tells the later blocks at once. In the emulation with 64 times as many looks before giving up, that part takes 30 s, and before it did not end in 500.

## History

- 2026-12-24 · Opened with the kernels, before any run on a device.
- 2026-12-24 · Timed. The three forms are the default, each at the rows where it can gain.
- 2026-12-25 · The final kernels timed, with experts missing too. A shorter choice of the experts gained nothing clear and was left out.
- 2026-12-25 · The router product has 64 threadgroups in all, after the runs with 16, 32 and 64 a slice. A second run confirms the gain from 2 to 8 rows.
- 2026-12-25 · On GitHub's virtual M1 a plain row changed bits of a pass of eight rows (run 51733942520), and on the M5 Pro none. The kernel that adds a row is another one there, and fast math rounds the two apart. The mixes and the dense products take safe math on other chips, as the expert step does. The M5 Pro keeps its kernels.

## Next step

[Issue #116](https://github.com/ddonofrio/lwie/issues/116) looks at the wait behind the route.
