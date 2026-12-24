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
- **Missing.** Every measurement on the Mac mini.

## History

- 2026-12-24 · Opened with the implementation, before any measurement.

## Next step

Time the arms `walk-wait-4`, `walk-wait-8` and `walk-wait-16` with those of QWEN4-33.
