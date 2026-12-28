# QWEN4-90 · Where can the routed experts of a long prompt still save time?

**Status.** Confirmed · **Stage.** Used by default · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompt chunks of 256 to 2,048 rows · **Opened.** 2026-12-25

## Question

Splash reads a prompt of 100,000 tokens in 42.9 s and LWIE in 45.5 ([the report](../../benchmarks/results/qwen4-prompt/README.md)). How much of the difference lies in the routed experts, and can they take it back with the same bits?

| | |
| --- | --- |
| Observation | At 2,048 rows both products take 4.82 ms for a block and chunk, and Splash's 4.58 ([QWEN4-81](qwen4-81.md)). Over 40 blocks and 49 chunks that is 0.4 to 0.5 s (*arithmetic*), less than a fifth of the difference |
| Hypothesis 1 | Splash's lead is a fixed time for each threadgroup. Every threadgroup walks the same 64 groups of inputs. Our kernel computes the places of four outputs again at each of them, and Splash's adds to pointers that it made once |
| Hypothesis 2 | The sum reads eight outputs of a row four values at a time, and looks up the same weights again for each four |
| Hypothesis 3 | A block with experts from the SSD runs in parts, and each part adds its experts apart. A single sum after the last part reads and writes the output of the block once |
| Prediction | 1 takes most of 0.24 ms, 2 up to 0.1 ms, and 3 up to 0.24 ms where half of the experts come from rooms |
| Control | `ExpertForm::BEST` in the same process, and once more as the last arm |
| Invariants | The same bits in every form |

## Forms

| Form | What it does |
| --- | --- |
| `advance` | A lane finds its place in a matrix once, for experts of the store and of rooms |
| `advance` without `once` | Also, each lane decodes the scales of its four outputs, as Splash's kernel does |
| `eights` | The sum loads eight values at once, and the weights of a row once |
| `one_sum` | The experts of a block are added once, after the last part. The outputs of all of them have memory already, because the experts of a group run together |

## Evidence

**These times came before [the rule for timing](../../benchmarks/steady.md) and do not count as results.** They ran in 20 seconds, with the forms in turns in one process. They say which forms are worth the rule.

Kernels alone at `9dc8d9f0`, two blocks and four chunks, medians of eight rounds, milliseconds of the device for a block and a chunk. The two runs of 2,048 rows are given one after the other.

| Rows | From rooms | Stage | Control | `advance` | `eights` | Both | Splash |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2,048 | none | Gate and up | 3.266, 3.270 | 3.231, 3.225 | 3.258, 3.272 | 3.222, 3.219 | 3.059, 3.183 |
| | | Down | 1.554, 1.559 | 1.530, 1.543 | 1.561, 1.563 | 1.540, 1.542 | 1.530, 1.598 |
| | | Sum | 0.364, 0.360 | 0.358, 0.359 | 0.354, 0.355 | 0.355, 0.356 | |
| 2,048 | half | Gate and up | 3.425, 3.419 | 3.380, 3.379 | 3.411, 3.418 | 3.377, 3.380 | |
| | | Down | 1.686, 1.686 | 1.660, 1.662 | 1.677, 1.680 | 1.668, 1.673 | |
| | | Sum | 0.604, 0.610 | 0.604, 0.611 | 0.591, 0.597 | 0.594, 0.600 | |
| 256 | none | Gate and up | 0.687 | 0.680 | 0.690 | 0.679 | 0.612 |
| 256 | half | Gate and up | 0.808 | 0.801 | 0.810 | 0.801 | |

- The control again differs from itself by up to 1.0% over all stages together, so the stages decide and not the totals.
- In a prompt of 99,000 tokens 20.7% of the tiles come from rooms, and a block runs in 2.1 parts on average (*counts of one run*). The first product takes 5.58 s there, the second one 2.72 and the sum 0.93.

### Whole prompts under the rule

28 December 2026, 0da66264 with these forms, the fan at its maximum. 16,000 tokens, four accepted processes with two visits each in mirrored order, rows cached. First token in ms:

| Form | Median | Lowest to highest | Against the control, same visit | Faster in |
| --- | ---: | ---: | ---: | ---: |
| Control | 5,382.6 | 5,371.8 to 5,388.4 | | |
| `advance` | 5,370.5 | 5,357.5 to 5,377.5 | -11.3 | 8 of 8 |
| `eights` | 5,383.1 | 5,373.5 to 5,387.6 | +0.8 | 4 of 8 |
| `one_sum` | 5,344.1 | 5,329.1 to 5,347.7 | -38.7 | 8 of 8 |
| **All three** | **5,330.8** | 5,319.2 to 5,336.0 | **-52.0** | 8 of 8 |

The first token, the next one and the margin between them are the same in every arm. The largest footprint is 18.99 GB, and swap stayed at 580 MB.

The form that became the default, `advance` with `one_sum`, against the one before, in the same way:

| Tokens | Before | Default | Same visit | Faster in |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 189.7 (180.1 to 196.2) | 187.9 (180.4 to 194.5) | -0.3 | 5 of 8 |
| 1,000 | 359.0 (357.7 to 360.2) | 357.1 (356.0 to 358.8) | -2.1 | 8 of 8 |
| 4,000 | 1,327.5 (1,323.4 to 1,331.5) | 1,314.4 (1,311.5 to 1,321.2) | -13.1 | 8 of 8 |

At 64 tokens single pairs differ by up to 10 ms in both directions, so nothing shows there. The tokens and the margins are the same at every length.

## Reading before the rule

- **`advance` takes 1.0% to 1.5% off both products** at 2,048 rows, in both runs. That is a fifth of Splash's lead on gate and up. The rest is not explained.
- **`eights` takes 1% to 3% off the sum.**
- **Parts make the sum longer:** 0.60 against 0.36 ms with half of the experts in rooms. `one_sum` had no time yet.

## Conclusion

- **`one_sum` gives most of the gain**, 0.7% of the first token at 16,000 tokens, and `advance` 0.2%. Both are on by default. Together they give 0.6% at 1,000 tokens and 1.0% at 4,000. A block whose experts are all in the store runs in one part, so its sum stays in that part's command.
- **`eights` shows no gain on whole prompts** and is out of the code. The sum is too short a part of a prompt for its 1% to 3%.

## Next step

The rest of Splash's lead on gate and up at 2,048 rows is not explained.

## Record

- 2026-12-25 · Opened, with times of the kernels alone.
- 2026-12-28 · Confirmed on whole prompts. `advance` and `one_sum` are the default.
