# QWEN4-62 · Does the draft guess faster from a short list of tokens?

**Status.** Open · **Stage.** Prototype · **Scope.** DFlash2 for Qwen4-35B-A3B on Apple M5 Pro, one sequence · **Opened.** 2026-12-24

## Reason

[Issue #141](https://github.com/ddonofrio/lwie/issues/141) asks to take the draft's read of the target's head out of the cycle, or most of it. The draft only ranks tokens there, and the target tests each guess.

## Explanation

| Field | Record |
| --- | --- |
| Observation | In 8 recorded replies of 1,015 starts each, 96% of the starts read 95,744 tokens of the head and 4% read all. None took the middle range. That is 161 MB in most runs, beside about 150 MB of the draft's own matrices |
| Mechanism | Most next tokens are frequent, or in the text, or among the target's best after an earlier token. A run that scores only those reads 28 to 35 MB. Competing explanation: the head runs beside or behind other work, so fewer bytes save less time than they need alone, or the lost guesses cost more |
| Prediction | The draft run is at least 0.3 ms shorter, and the tokens of a pass fall by less than 1% |
| Limit of the gain | 0.44 ms a cycle at the 307 GB/s that Apple states |
| Control | Splash's ranges without a list. In the joined engine that is the arm without a letter, and `l` adds the list |
| Inputs | The records of issue #121 for the lists. The texts and captures of issue #43 and the prompts of issue #42 on the Mac |
| Invariants | A listed token has the score that the whole head gives, bit by bit. No token is a candidate twice. The list never changes which text is right, only the guesses. A seed repeats its text |
| Falsifier | A time a token that is not lower with the list |
| Measurement | `examples/draft time`: each range with no list, 1,024 and 4,096 tokens, and with 64 new rows. `examples/speculate`: arms `1x4` and `1x4l`, in the order ABBA, when sampling and at temperature 0 |
| Decision | On by default if the time a token is lower. If it wins for one kind of text only, it stays on only there |

## Scores in the replay

All of it is modeled with the costs of issue #121 and 1.79 ms for the whole head. "Kept" is the share of the text's next tokens among the draft's 16 that the list still holds, when sampling.

| List | Tokens | Kept | Speed, sampled |
| --- | ---: | ---: | ---: |
| The text | 548 | 76% | −18.5% |
| The text and the best 20 | 2,950 | 96% | −1.0% |
| Lowest 16,384 IDs | 16,704 | 92% | −4.3% |
| Lowest 16,384 IDs and the text | 16,749 | 96% | −0.4% |
| Lowest 8,192, the text and the best 20 | 10,117 | 99% | +1.7% |
| **Lowest 16,384, the text and the best 20** | 17,888 | 99% | **+2.3%** |
| Lowest 32,768, the text and the best 20 | 33,850 | 100% | +2.1% |

| Misses allowed among the last 32 tokens | Sampled | Temperature 0 |
| --- | ---: | ---: |
| None | +1.6% (+1.2 to +1.9) | +0.9% (−0.2 to +1.8) |
| **One** | **+2.1% (+1.7 to +2.6)** | **+1.3% (+0.2 to +2.2)** |
| Two | +2.2% (+1.6 to +2.7) | +0.7% (−0.4 to +1.8) |

- Tokens that the draft ranked high in earlier runs add nothing. It can only rank tokens that it already reads.
- A start of the reply on the larger range did not beat the rule.
- At temperature 0 the records lack the target's best 20. Those of the model's own block stand in for them, which gives 0.4 points less when sampling.
- The list and the rule were chosen on the replies that score them, which favors the winner a little.
- The scores do not have the flatter odds that the loop now draws from.

## Evidence

- [The rule and the table](../../modules/apple-m5-pro/qwen4/draft.md#fewer-tokens-to-score)
- Code: [the list](../../modules/apple-m5-pro/qwen4/compute/src/draft/list.rs), [the run](../../modules/apple-m5-pro/qwen4/compute/src/draft/run.rs) and [the loop's side](../../modules/apple-m5-pro/qwen4/compute/src/speculation/device.rs)
- Tests: [the list](../../modules/apple-m5-pro/qwen4/compute/tests/draft.rs) and [its scores against those of the whole head](../../modules/apple-m5-pro/qwen4/compute/tests/draft_run.rs)
- **Missing.** Every run on a device, and the program that scored the lists, which is not in the repository.

## History

- 2026-12-24 · Opened with the count and the scores. The kernels ran only in the emulation of the GPU on Linux, where listed tokens got the bits of the whole head. The test failed, as it should, for each of six errors put into the code.

## Next step

Time the arms on the Mac mini. If the list loses there, score the four high bits of each weight instead, once [issue #97](https://github.com/ddonofrio/lwie/issues/97) decides whether the head is stored that way.
