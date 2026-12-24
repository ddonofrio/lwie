# QWEN4-64 · Does a cheap form of the model's own block pay as a second opinion?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B UD-IQ4_XS with incoai's DFlash2, recorded replies of 1,024 tokens · **Opened.** 2026-12-24

## Reason

[Issue #144](https://github.com/ddonofrio/lwie/issues/144). The model's own block, joined with the draft, is the only source of odds that keeps clearly more first guesses ([QWEN4-61](qwen4-61.md)). Whole, it costs about what it gives.

## Explanation

| Field | Record |
| --- | --- |
| Observation | With the block's 20 best tokens the first guess stays 75.7% of the time against 70.6%. The replay gives 3.1% more speed when sampling and 2.9% at temperature 0, before any cost. It breaks even at 0.65 ms a cycle |
| Mechanism | The target tests every guess, so a coarse block can cost kept guesses and never the text. It reads the trunk's streams, which hold most of what the target knows, so its experts and its long attention may add little |
| Prediction | 1. Scores for all 16 candidates add under 0.3 points over the 20 best tokens. 2. Four experts lose under 0.3 points, and none lose 1 to 2. 3. The 64 most used experts take 60% to 75% of the routes, and running only those loses under 1 point. 4. Seeing only the rows that ended a cycle loses under 0.5 points. 5. A window of 256 tokens loses under 0.2 points. 6. Q4_K experts lose under 0.1 points |
| Control | The whole block on the same starts, and the draft alone |
| Inputs | The four sampled replies of QWEN4-16 and the four at temperature 0. [The forms](../../benchmarks/replay/forms-block.json) |
| Invariants | Weights that join the two odds, and the experts kept in memory, come from texts of other prompts than the scored one. Forms run on the scalar reference |
| Falsifier | No form under the stand-in's cost leaves 0.2 ms below its break-even |
| Measurement | Points of the first guess, modeled speed before cost, and the break-even in ms a cycle |
| Decision | Stop rule 1 of the ticket. If a form passes, its time beside the draft is measured on the Mac |

## Evidence

- Code: [the forms on the reference](../../modules/apple-m5-pro/qwen4/compute/src/reference/opinion.rs), [the program](../../modules/apple-m5-pro/qwen4/compute/examples/second_opinion.rs) and [the tests](../../modules/apple-m5-pro/qwen4/compute/tests/reference.rs)
- **Missing.** Every score. The Q4_K encoder is written for this study and is not llama.cpp's, so its loss is an upper bearing.

## History

- 2026-12-24 · Opened before the first run.

## Next step

Run the forms on the Mac's CPU, on a turn of its own, and score them.
