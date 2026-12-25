# QWEN4-61 · Do better odds for the draft's candidates keep more guesses?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B UD-IQ4_XS with DFlash2, recorded replies of 1,024 tokens · **Opened.** 2026-12-24

## Reason

[Issue #140](https://github.com/ddonofrio/lwie/issues/140), from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). When sampling, a guess is kept with the share that the target's odds and the draft's have in common. Any odds give the target's text, so odds fitted to this model could keep more guesses without time in the pass.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The first guess stays 69% to 71% of the time, and 75% when the model's own block chooses among the same 16 candidates ([QWEN4-16](qwen4-16.md)) |
| Mechanism | The loop takes the softmax of the draft's scores as its odds. A temperature for each level, a cut, or other knowledge of the place, such as the text so far and the run of the draft before, could bring them nearer to the target's |
| Prediction | 1. The 16 candidates hold more than 90% of the target's odds at the first level, so the ceiling does not stop the study. 2. A temperature for each level gives under 1% more tokens per pass, because the draft was trained on such odds. 3. The run before gives under 1 point at the first level. 4. All of them together stay under 2% of speed |
| Control | The draft's own odds without a cut, on the same starts, and the loop of issue #90 in [the replay](../../benchmarks/qwen4-replay.md) |
| Inputs | The four sampled replies of QWEN4-16, and the four at temperature 0 for the order of the candidates |
| Invariants | The rule of the test stays, so the text follows the target. Weights are fitted on texts other than the scored one |
| Falsifier | The share kept with fitted odds on a text left out is not above the draft's own |
| Measurement | The share kept by level, tokens per cycle and modeled milliseconds per token in the replay |
| Decision | If the ceiling is within 3 points at the first level, stop. Otherwise a source of odds goes into the loop only if speed rises on texts left out |

## Evidence

- [Scores of every source and factor](../../modules/apple-m5-pro/qwen4/guessing.md#better-odds-for-the-guesses), modeled in the replay, with [the arms](../../benchmarks/replay/arms-odds.json)
- Code: [the odds of a level](../../modules/apple-m5-pro/qwen4/compute/src/speculation/tree.rs) and [their test](../../modules/apple-m5-pro/qwen4/compute/tests/speculation.rs)
- **Refused guesses.** 80 rows of the scalar reference (`refused-rows.txt`, SHA-256 `d65672d81c742ae4fda3dbc6b2c6d114ca2311a4d5b47b0c3a0702ba5a1f8b91`). They add nothing: 56.1% kept with them, 56.6% without
- **Missing.** A measurement on the Mac, with the factor and without

| Prediction | Result |
| --- | --- |
| 1. The candidates hold more than 90% at level 1 | Held, 95.1% against 70.6% kept |
| 2. A temperature gives under 1% | Held, but the other way round: the tree wants flatter odds, +0.8% when sampling |
| 3. The run before gives under 1 point | Held, it gives nothing |
| 4. All together under 2% | Held without the block, which gives 3% before its cost |

## History

- 2026-12-24 · Opened before the first count.
- 2026-12-24 · Ceiling, fits and replay done. Factor 0.75 goes into the loop when sampling.
- 2026-12-25 · Scored the target's odds after 80 refused guesses. No gain, so the loop goes on without them.

## Next step

One arm on the Mac with the factor and one without, in the comparisons of issue 90.
