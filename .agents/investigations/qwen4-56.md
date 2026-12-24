# QWEN4-56 · Do the route and the sum of the expert step cost less when threadgroups share the rows?

**Status.** Open · **Stage.** Prototype · **Scope.** Expert step of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro with 24 GiB, 40 blocks as a chain without the rest of the model · **Opened.** 2026-12-24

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

`Sharing` in the options of the step chooses them. Every arm is off by default until the runs.

- **Each row alone.** The last threadgroup of down used to add every row into its streams. Now a threadgroup counts the experts of a row that have ended, and the one that brings the last adds the row. Rows end at different times, so the sums overlap with products that still run.
- **Four rows in one reduction.** The router product adds the 32 lanes of each output for four rows at once.
- **Slices.** The router product gets threadgroups of its own for each four rows, from five rows on.

- **Plain row.** `Operands::output` lets a block write the output of a row as it is, and the dispatch that norms the streams for the next mix adds it, as Splash does. A chain can hold both forms. The thread of the mixes measured that cut on the dense part of the chain, with the shared expert in place of the step: Splash's cut wins at one row and from five on, and at 2 to 4 rows the products of the mix add ([QWEN4-32](qwen4-32.md)). The sum of the step costs more than that of the shared expert, so arms 16 to 22 time each norm with the whole next mix after the step.

The choice of the experts is left out. QWEN4-36 already shares it among the SIMD groups of a threadgroup.

## Evidence

- Code: [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/expert_step.metal), [the options](../../modules/apple-m5-pro/qwen4/compute/src/expert_step/device.rs), [the timing program](../../modules/apple-m5-pro/qwen4/compute/examples/expert_step_time/run.rs), arms 0, 4 and 11 to 15, and 16 to 22 with the next mix
- [The device test](../../modules/apple-m5-pro/qwen4/compute/tests/expert_step.rs) compares the bits of every form. It has not run on a device.
- The kernels ran as C++ on a CPU, one block at 1 to 16 rows, with and without misses, threadgroups in three orders at 8 rows and in one at the others. The streams have the bits of the present form in every case that ran both. That run says nothing about time.

## History

- 2026-12-24 · Opened with the kernels, before any run on a device.

## Next step

The timing on the Mac mini.
