# QWEN4-59 · Does a verify row pay for the new experts that its place brings?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, recorded routes and replies, times modeled from the verify pass of [QWEN4-40](qwen4-40.md) · **Opened.** 2026-12-24

## Reason

[Issue #138](https://github.com/ddonofrio/lwie/issues/138), from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). In the verify pass a tree of 8 rows takes 5.0 ms more than 8 copies of one token, and it holds 20 more experts a block. The loop prices a row by its number in the pass and not by what it brings.

## Explanation

| Field | Record |
| --- | --- |
| Observation | An expert that only one more row uses costs about 6 µs a block, near what its bytes need. A refused row brings as many as a kept one ([QWEN4-15](qwen4-15.md)) |
| Mechanism | A second child of a row reads the same history as the first. If that makes them share experts, it is cheaper than a deeper row at the same place in the pass, and the loop can take it at a lower chance |
| Prediction | 1. The new experts of a row differ by 10% or more between a second child and a deeper row. 2. The two prices gain under 1% of speed against one price for each number of rows |
| Control | [Each row by its cost at 0.11 tokens a millisecond](../../modules/apple-m5-pro/qwen4/guessing.md#with-the-first-measured-passes), under the same time table, which charges every tree by its shape |
| Inputs | Routes of eight recorded replies and of 80 refused branches of the draft on them, 40 on code and 40 on prose. The replies of [QWEN4-52](qwen4-52.md) for the score |
| Invariants | The table gives the measured time for the trees that were timed. Equal prices choose the rows chosen before |
| Falsifier | Under 10% of difference in the counts, or no gain in the replay |
| Measurement | New experts of a block by place, and modeled milliseconds a token over 256 replays of each text |
| Decision | The loop takes the second price if it gains when sampling and does not lose at temperature 0. A record on the Mac is worth its time only if a perfect price could gain more than the noise there |

## Evidence

- Code: [the count](../../benchmarks/row_experts.py), [the price in the tree](../../modules/apple-m5-pro/qwen4/compute/src/speculation/tree.rs) and [in the replay](../../modules/apple-m5-pro/qwen4/compute/src/speculation/replay.rs)
- Tests: [of the count](../../benchmarks/tests/test_row_experts.py) and [of the replay](../../modules/apple-m5-pro/qwen4/compute/tests/replay.rs)
- [Every figure and arm](../../modules/apple-m5-pro/qwen4/row-price.md)
- **Missing.** Nothing here ran on the Mac. No record has two refused children of one row, so a third child counts as a second one

| Prediction | Result |
| --- | --- |
| 1. 10% or more between places | Held, counted: 16% fewer at the third row, 22% at the fourth, 37% at the ninth |
| 2. Under 1% of speed | Held, modeled: +0.2% when sampling and +0.4% with the misses of a long reply. At temperature 0 the replay cannot tell it from nothing |

## History

- 2026-12-24 · The first count was made before this entry was written, so the first prediction is not blind. The second was written by the replay's thread before the arms ran.
- 2026-12-24 · A bound was scored: a loop that knew the new experts of every single row would gain 0.45% when sampling. The record on the Mac and the engine's option for it were not built.

## Next step

The speculation loop takes the second price. Its gain is below what a comparison on the Mac resolves, so it goes in with that comparison and is not measured alone.
