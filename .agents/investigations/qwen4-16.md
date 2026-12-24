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
- [Guesses kept by the two DFlash2 drafts](../../modules/apple-m5-pro/qwen4/prediction-block.md#guesses-kept), RadixArk's and incoai's, on eight replies. Splash's own draft confirms the FP32 one on eight starts ([check](../../benchmarks/check_dflash.py))
- **Missing.** The guesses of the prediction block, from the scalar reference on the same replies.

## History

- 2026-12-24 · Opened from issue #50. The accounting, the DFlash2 reference and the cost table were written without the Mac.
- 2026-12-24 · Both DFlash2 drafts measured on the Mac. incoai's keeps more guesses than RadixArk's when sampling, 1.5% to 2.1% more tokens per pass, and costs the same. At temperature 0 there is no clear difference.

## Next step

Record the block's guesses on the same replies with the scalar reference, `--draft 7`, and score the block against both DFlash2 drafts.
