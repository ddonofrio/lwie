# QWEN4-65 · Can the draft's run lose the time that it spends beyond its reads, outside the head?

**Status.** Open · **Stage.** Prototype · **Scope.** DFlash2 for Qwen4-35B-A3B on Apple M5 Pro, eight rows, one sequence · **Opened.** 2026-12-25

## Reason

[Issue #149](https://github.com/ddonofrio/lwie/issues/149). A run takes 1.975 ms in every cycle ([QWEN4-41](qwen4-41.md)), of which the head takes about 0.70. Prose keeps few tokens a cycle, so it pays most for a fixed cost.

## Explanation

| Field | Record |
| --- | --- |
| Observation | In the first form of the kernels, the parts outside the head took 1.48 to 1.57 ms alone. Their 175 MB need 0.57 ms at 307 GB/s. The attention took 0.36 to 0.46 for 0.07 of reads, the convolution weights 0.17 for 0.02, and down 0.23 for 0.12 |
| Mechanism | The attention multiplies in the general registers and reads FP32. The small products divide their reads among few SIMD groups, and each group waits for one read after the other. The products multiply 16 rows for 8. Competing explanation: a short dispatch costs a fixed time that no form of its kernel changes |
| Prediction | The attention with its join takes less than 0.20 ms. Eight SIMD groups save 0.05 ms or more over the products, and so does one number for each value |
| Limit of the gain | About 0.7 ms a run, if every part reached the stated bandwidth |
| Control | The default of QWEN4-41, twice in the same program, and that entry's program at `e9f51be2`, because the sums of every form now lie closer together |
| Inputs | The texts, captures and draft of QWEN4-41 |
| Invariants | Eight SIMD groups give the bits of the default. Every form gives the same bits twice, however the rows of the window arrive |
| Falsifier | No form shortens its own dispatches by 0.03 ms, or all together shorten the run by less than 0.15 |
| Measurement | `examples/draft time`: the median of 101 runs of each arm in turns, and each dispatch alone for each arm. `record` for each form that wins time, then `drafts.py score` for the tokens a pass |
| Arms | The window in int8 with 2, 4 and 8 parts, and in BF16 with 4. Eight SIMD groups. One tile for each threadgroup, with four and eight SIMD groups. Two SIMD groups for gate and up. One number for each value. Int8 with eight groups and one tile, with and without the second numbers |
| Decision | A form becomes the default if the time a token is lower, from the run's time and the tokens a pass |

## Evidence

- [The forms](../../modules/apple-m5-pro/qwen4/draft.md#forms-still-to-be-timed), [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/draft/kernels.metal) and [the program](../../modules/apple-m5-pro/qwen4/compute/examples/draft/run.rs)
- [The device tests](../../modules/apple-m5-pro/qwen4/compute/tests/draft_run.rs), which pass in the emulation of the GPU on Linux
- **Missing.** Every run on a device.

In the emulation, on a random draft of one layer, against the default: 112 candidates over seven rows, and the largest difference of a common candidate's score. Random weights make the attention flat, so they say little about the real draft.

| Form | 150 rows in the window | 2,090 rows |
| --- | ---: | ---: |
| BF16 in the matrix units | 112, 0.05 | 108, 0.25 |
| Int8 in the matrix units | 108, 0.22 | 110, 0.27 |
| One number for each value | 109, 0.18 | |

The difference of BF16 at 2,090 rows comes with the seven oldest tokens that the form leaves out.

## History

- 2026-12-25 · Opened before any run on a device.
- 2026-12-25 · Added one tile for each threadgroup, still before any run. The convolution weights have 8 groups for 16 cores, and the target's stream mixes had gained from more and smaller groups.

## Next step

Time the arms on the Mac mini, in this order: the device tests, `time` with every arm, `time` of `e9f51be2`, `time` again. Then `record` the seven texts with the arms that win and with the default, and score them.
