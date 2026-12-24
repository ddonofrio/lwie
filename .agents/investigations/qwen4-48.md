# QWEN4-48 · Store the recurrent state in some passes only

**Status.** Open · **Stage.** Prototype · **Scope.** Recurrent blocks of Qwen4-35B-A3B on Apple M5 Pro, isolated kernel, 1 to 16 rows · **Opened.** 2026-12-24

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

## Next step

Make a waiting row cheaper. The outputs now come from the state before the pass, by queries that go back over the rows before them. In a pass that does not store, a query can go back over the waiting rows too, and the state needs no update in registers. Hypothesis: a waiting row then costs each row of the pass one product of 128 values and one more term in each sum, instead of an update of the whole state, so that waiting pays at more sizes and for more rows. Arms: `store` (control), `apply-4` and `apply-8` (as measured above, with the new outputs), `wait-4`, `-6`, `-8`, `-12` and `-16`. The lowest mean at each number of rows goes in. A number that wins by less than the spread between two runs does not count.
