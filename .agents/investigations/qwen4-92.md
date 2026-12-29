# QWEN4-92 · Does a cheap form of the model's own block pay as a second opinion?

**Status.** Rejected · **Stage.** Device test · **Scope.** Qwen4-35B-A3B UD-IQ4_XS with incoai's DFlash2, recorded replies of 1,024 tokens · **Opened.** 2026-12-24

## Reason

[Issue #144](https://github.com/ddonofrio/lwie/issues/144). The model's own block, joined with the draft, is the only source of odds that keeps clearly more first guesses ([QWEN4-61](qwen4-61.md)). Whole, it costs about what it gives.

## Explanation

| Field | Record |
| --- | --- |
| Observation | With the block's 20 best tokens the first guess stays 75.7% of the time against 70.6%. The replay gives 3.1% more speed when sampling and 2.9% at temperature 0, before any cost. It breaks even at 0.65 ms a cycle |
| Mechanism | The target tests every guess, so a coarse block can cost kept guesses and never the text. It reads the trunk's streams, which hold most of what the target knows, so its experts and its long attention may add little |
| Prediction | 1. Scores for all 16 candidates add under 0.3 points over the 20 best tokens. 2. Four experts lose under 0.3 points, and none lose 1 to 2. 3. The 64 most used experts take 60% to 75% of the routes, and running only those loses under 1 point. 4. Seeing only the rows that ended a cycle loses under 0.5 points. 5. A window of 256 tokens loses under 0.2 points. 6. Q4_K experts lose under 0.1 points |
| Control | The whole block on the same starts, and the draft alone |
| Inputs | The four sampled replies of QWEN4-16 and the four at temperature 0. [The forms](https://github.com/ddonofrio/lwie/blob/95430c05/benchmarks/replay/forms-block.json) |
| Invariants | Weights that join the two odds, and the experts kept in memory, come from texts of other prompts than the scored one. Forms run on the scalar reference |
| Falsifier | No form under the stand-in's cost leaves 0.2 ms below its break-even |
| Measurement | Points of the first guess, modeled speed before cost, and the break-even in ms a cycle |
| Decision | Stop rule 1 of the ticket. If a form passes, its time beside the draft is measured on the Mac |

## Evidence

- Code: [the forms on the reference](https://github.com/ddonofrio/lwie/blob/95430c05/modules/apple-m5-pro/qwen4/compute/src/reference/opinion.rs), [the program](https://github.com/ddonofrio/lwie/blob/95430c05/modules/apple-m5-pro/qwen4/compute/examples/second_opinion.rs) and [the tests](https://github.com/ddonofrio/lwie/blob/95430c05/modules/apple-m5-pro/qwen4/compute/tests/reference.rs)
- **Results:** [every form](../../benchmarks/results/qwen4-own-block/README.md), counted on the reference and modeled in the replay
- **No form passes when sampling.** The issue's stand-in for the time of the block is 0.40 ms at three rows and 0.29 at one. With it the whole block ends between 0.2% slower and 0.4% faster when sampling, and 0.8% to 1.5% faster at temperature 0. The next best form, one row a cycle with 128 experts, ends within 0.3% of nothing when sampling.
- **Predictions.** 1 holds: +5.10 points against +5.1 with the 20 best tokens. 2 holds for four experts (0.2 points lost) and fails for none: 4.2 points lost, not 1 to 2. 3 fails: 64 experts take 59% of the routes when sampling and 46% at temperature 0, and holding only those loses 2.2 points. 4 fails: one row a cycle loses 2.0 points. 5 holds: 0.1 points. 6 holds: 0.03 points.
- **What the block knows is in its experts and in a row for each token**, the two parts that cost the most.
- **The block does not hide beside the draft.** On the Mac mini it adds 0.35 ms to the draft's command when sampling and 0.41 at temperature 0 in its best place ([table](../../benchmarks/results/qwen4-own-block/README.md#its-time-beside-the-draft), [program](https://github.com/ddonofrio/lwie/commit/c0808b2ec24790035af47ef61242fad1fc01c255)). With no cost it would have left 2.0% to 2.6% and 3.0% to 3.6%.
- **Limits.** The stand-in is a block of the trunk with one more product and mix, not the model's own block. The Q4_K encoder is written for this study and is not llama.cpp's.

## History

- 2026-12-24 · Opened before the first run.
- 2026-12-25 · 34 forms scored on the Mac mini. Stop rule 1 is met when sampling.
- 2026-12-28 · The rule for step 2 written, before its run on the Mac. The replay of `main`'s loop gives +3.3% when sampling and +3.4% at temperature 0, before cost.
- 2026-12-28 · Step 2 run on the Mac mini. The block adds 0.39 ms a cycle when sampling and 0.44 at temperature 0, against limits of 0.20 and 0.23. Rejected.
- 2026-12-29 · [An independent review](https://github.com/ddonofrio/lwie/issues/144#issuecomment-8190712825) found the evidence sufficient. The forms, the program, its script and its tests left the code.
- 2026-12-29 · The review [withdrew that verdict](https://github.com/ddonofrio/lwie/issues/144#issuecomment-8192456363). The limits are targets, and the net is about zero with an interval on both sides, so nothing shows a loss. The removal waits for more replies at temperature 0 in the replay, with the program at `95430c05`.

## Rule of step 2, written before its run

The run times the block's stand-in beside the draft in one command. It times commands and not replies, at 2.70 rows when sampling and 3.10 at temperature 0. The limits are modeled: they leave 1% of speed after the estimated cost of 348 expert slots.

- **At most 0.20 ms more a cycle when sampling:** build the block. The measured speed of the built form then decides whether it goes in.
- **More than that, and at most 0.23 ms at temperature 0:** build it for temperature 0 only, and judge it there on the same text in both arms, cycle by cycle.
- **More in both:** close the issue with the figures. This is what came out.
- **No answer** if the draft differs from itself by more than 0.05 ms, or if a text is refused twice.

## Next step

None planned. At temperature 0 the replay's gain is the wide part, 1.8% to 5.0% from four texts, and not the time. More replies at temperature 0 in the replay, without the GPU, would narrow it. Open it again if the draft's run gets heavy steps that wait for each other, where the block could hide, or if a form keeps the block's 5 points at half its time.
