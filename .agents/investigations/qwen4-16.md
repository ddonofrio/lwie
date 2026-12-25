# QWEN4-16 · The model's own prediction block against DFlash2

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, one sequence · **Opened.** 2026-12-24

## Reason

[Issue #50](https://github.com/ddonofrio/lwie/issues/50), part of [#41](https://github.com/ddonofrio/lwie/issues/41). Several tokens per pass is LWIE's largest gain on Qwen3.5. Qwen4's file carries a prediction block that Splash never loads, and nobody has measured it.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash emitted 2.6 tokens per cycle with DFlash2 and kept 58% of the guesses, in an uncontrolled run (#41) |
| Mechanism | The block reads the target's last streams and each guessed token, so its first guess should be the better one. Its chain repeats its weights and the head for each guess and loses accuracy with depth. DFlash2 makes seven guesses in one run |
| Prediction | The block keeps more first guesses than DFlash2. DFlash2 is cheaper per guess: at least 5 times fewer bytes for seven guesses with the 96,064-row head. The sign of the result in tokens per second is open |
| Control | DFlash2 on the same starts of the same texts, computed from the target rows that Splash captured |
| Inputs | Replies of [#42](https://github.com/ddonofrio/lwie/issues/42), code and prose: series L, sampled as the launch does, and series G at temperature 0. Later the long sessions of #49 |
| Invariants | Both drafts score the same starts against the same target odds. Tokens outside the target's odds stay close to zero |
| Falsifier | For the block: its tokens per pass, at every depth and tree, do not cover its extra cost over DFlash2 |
| Measurement | The [protocol](../../benchmarks/qwen4-drafts.md). Expected passes along the text, with intervals from blocks of 128 tokens |
| Decision | The maintainer chooses the draft with the result in front of them |

## Evidence

- [Protocol](../../benchmarks/qwen4-drafts.md), [scoring tool](../../benchmarks/drafts.py), [DFlash2 in FP32](../../benchmarks/dflash.py) and their tests ([scoring](../../benchmarks/tests/test_drafts.py), [DFlash2](../../benchmarks/tests/test_dflash.py))
- [Cost of a guess](../../modules/apple-m5-pro/qwen4/prediction-block.md), from tensor sizes and Splash's code
- [Guesses kept by the block and by two DFlash2 drafts](../../modules/apple-m5-pro/qwen4/prediction-block.md#guesses-kept), RadixArk's and incoai's, on eight replies, and [what they mean in time](../../modules/apple-m5-pro/qwen4/prediction-block.md#what-it-means-in-time). Splash's own draft confirms the FP32 one on eight starts ([check](../../benchmarks/check_dflash.py))
- **Missing.** Text after the reasoning closes, and times in an engine of LWIE.

## History

- 2026-12-24 · Opened from issue #50. The accounting, the DFlash2 reference and the cost table were written without the Mac.
- 2026-12-24 · Both DFlash2 drafts measured on the Mac. incoai's keeps more guesses than RadixArk's when sampling, 1.5% to 2.1% more tokens per pass, and costs the same. At temperature 0 there is no clear difference.
- 2026-12-24 · The block measured on the same replies. The first half of the prediction holds: it keeps more first guesses, 75% against 71%. Its later guesses fail much more often, so it gives 16% fewer tokens per pass as a chain of seven and 12% fewer with trees. With Splash's times it would only equal incoai's draft if its guesses were free, so the falsifier is met.
- 2026-12-24 · The block beside DFlash2 scored, after the review of pull request 75. It keeps up to 82% of the first guesses with two tries. The gain in speed is between -1.5% and +1.9% by an estimate that favors the block, so it stays open.

## Next step

The maintainer chooses the draft. The figures favor incoai's DFlash2. Once LWIE can time one block, time the block's first guess beside DFlash2 and decide whether to build it.
