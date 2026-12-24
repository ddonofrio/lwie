# QWEN4-48 · Store the recurrent state in some passes only

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Recurrent blocks of Qwen4-35B-A3B on Apple M5 Pro, isolated kernel, 1 to 16 rows · **Opened.** 2026-12-24

## Reason

Found while [QWEN4-33](qwen4-33.md) was written. The step applies kept rows from a tape. Nothing asks for them to reach memory in the very next pass.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Half of the traffic of a step is the state going back to memory, 62.9 MB. Splash writes it in every step |
| Mechanism | The kept rows stay on the tape for several passes. Each pass applies them in registers, and only a pass after which more than a given number could wait writes the state |
| Competing explanation | Applying the same rows again costs more arithmetic and more reads of the tape than the write costs |
| Prediction | A saving of up to 0.2 ms for each write that is left out, less 10 to 30 µs for each row applied again. The mean over the passes falls, most at one row |
| Control | The step that stores in every pass |
| Inputs | Those of [QWEN4-33](qwen4-33.md), with 1 to 4 kept rows a pass |
| Invariants | The arithmetic and its order are the same, so every bit is equal. The tape has 32 places for either form, so the memory is equal |
| Falsifier | No number of waiting rows lowers the mean time by more than the noise |
| Measurement | Mean GPU time of the passes, because passes that store and passes that do not differ. Up to 4, 8 and 16 waiting rows |
| Decision | The number of waiting rows with the lowest mean goes in, by row count if that differs |

## Evidence

- [The plan of a pass](../../modules/apple-m5-pro/qwen4/compute/src/recurrent.rs), `patience`, and its [tests](../../modules/apple-m5-pro/qwen4/compute/tests/recurrent.rs)
- Mac mini, M5 Pro, 100 rounds, two runs. Mean GPU milliseconds of a pass less that of the same kernel when it stores in every pass, applying the kept rows in registers ([QWEN4-33](qwen4-33.md) has the conditions):

| Rows, kept rows | Up to 4 wait | Up to 6 | Up to 8 | Up to 16 |
| --- | --- | --- | --- | --- |
| 1, 1 | -0.052 to -0.061 | -0.041 | -0.018 to -0.027 | +0.072 |
| 2, 2 | -0.033 to -0.040 | -0.031 | -0.014 to -0.016 | +0.083 |
| 4, 2 | -0.005 to +0.008 | -0.028 to -0.029 | -0.026 to -0.035 | +0.052 |
| 8, 3 | +0.004 to +0.005 | -0.002 to +0.011 | +0.003 to +0.009 | -0.011 |
| 8 in a tree, 3 | +0.003 to +0.018 | +0.004 | -0.020 to -0.029 | +0.060 |
| 16, 4 | 0.000 | -0.004 | 0.000 | 0.000 |

At one row a pass that does not store takes as little as 0.30 ms against 0.53, so the write costs about 0.23 ms and the rows applied again take most of it back.

## History

- 2026-12-24 · Opened with the implementation, before any measurement.
- 2026-12-24 · Measured with the walk. Waiting pays at 1 to 4 rows, with a different number at each. Waiting for 16 rows, the default until then, loses.
- 2026-12-24 · Measured with queries that go back over the waiting rows, at `f23a097`. Mean less that of the same kernel when it stores in every pass, two runs. The numbers count the rows that could wait after a pass:

| Rows, kept rows | Registers, 4 | Registers, 8 | 4 | 6 | 8 | 12 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1, 1 | -0.057, -0.062 | -0.024, -0.026 | -0.056, -0.065 | -0.052, -0.054 | -0.040, -0.046 | -0.015, -0.019 | +0.018, +0.012 |
| 2, 2 | -0.041, -0.037 | -0.018, -0.018 | -0.040, -0.045 | -0.044, -0.048 | -0.035, -0.036 | -0.006, -0.005 | +0.031, +0.031 |
| 4, 2 | +0.003, -0.007 | -0.033, -0.035 | +0.011, -0.008 | -0.043, -0.043 | -0.044, -0.054 | -0.012, -0.024 | +0.010, +0.010 |
| 8, 3 | -0.003, -0.001 | -0.010, -0.006 | -0.003, +0.004 | -0.003, -0.002 | +0.001, +0.001 | -0.044, -0.043 | -0.033, -0.024 |
| 8 in a tree, 3 | -0.006, +0.007 | -0.037, -0.027 | -0.007, +0.009 | 0.000, +0.002 | -0.035, -0.035 | -0.021, -0.016 | +0.032, +0.046 |
| 16, 4 | -0.009, -0.013 | -0.009, -0.012 | -0.004, -0.003 | -0.001, -0.006 | +0.002, -0.004 | -0.005, -0.004 | +0.003, -0.005 |
| 16 in a tree, 4 | -0.007, -0.010 | -0.009, -0.009 | -0.006, -0.004 | -0.004, +0.002 | +0.002, -0.003 | -0.026, -0.025 | +0.023, +0.019 |

Going back over the waiting rows ties with the registers at one row and wins at 2, 4 and 8.

The best number rises with the longest path of the pass: 4 at one row, 6 at two, 8 at four, 12 at eight. In each of those the pass stores when more than about four rows wait for it. That is the same rule at every size, so the plan now counts the rows that wait before a pass instead of those that could wait after it.
- 2026-12-24 · The rule that counts the rows that wait before a pass, at `8f15fa0`. Mean less that of storing in every pass, two runs:

| Rows, kept rows | 2 | 3 | 4 | 5 | 6 | 8 |
| --- | --- | --- | --- | --- | --- | --- |
| 1, 1 | -0.063, -0.067 | -0.062, -0.062 | -0.066, -0.069 | -0.055, -0.060 | -0.048, -0.059 | -0.038, -0.043 |
| 2, 2 | -0.042, -0.042 | -0.042, -0.044 | -0.048, -0.047 | -0.050, -0.047 | -0.032, -0.036 | -0.027, -0.022 |
| 4, 2 | -0.045, -0.042 | -0.046, -0.040 | -0.051, -0.047 | -0.048, -0.047 | -0.039, -0.033 | -0.024, -0.024 |
| 8, 3 | -0.001, +0.005 | -0.045, -0.039 | -0.043, -0.042 | -0.046, -0.037 | -0.030, -0.021 | -0.031, -0.031 |
| 8 in a tree, 3 | -0.001, -0.008 | -0.034, -0.035 | -0.038, -0.041 | -0.039, -0.038 | -0.016, -0.024 | -0.021, -0.021 |
| 16, 4 | -0.013, +0.007 | +0.003, 0.000 | -0.015, +0.011 | -0.007, 0.000 | -0.005, +0.004 | -0.009, +0.007 |
| 16 in a tree, 4 | +0.003, -0.001 | +0.005, +0.001 | -0.013, -0.026 | -0.019, -0.024 | -0.018, -0.026 | +0.025, +0.013 |

Four has the lowest mean, or is within 0.007 ms of it, in every shape but the chain of 16, where the arms do not differ by more than the two runs. It is the default. Five is as good within the noise.

## Next step

None here. The real mix of rows and kept rows comes with the speculation loop, which can time the default against storing in every pass.
