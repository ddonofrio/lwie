# QWEN4-75 · What does the long history cost a Qwen4 prompt, and how much of it can go?

**Status.** Open · **Stage.** Prototype · **Scope.** Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, rows that see more than 2,051 tokens · **Opened.** 2026-12-25

## Reason

[Issue #171](https://github.com/ddonofrio/lwie/issues/171). [The times by stage](../../benchmarks/results/qwen4-prompt/README.md) give 18.2 of the 80.3 s to the first token at 99,000 tokens to five stages: the scores of the blocks of tokens 8.7 s, their choice 0.6, and the values, scores and weights of the attention 6.1, 2.0 and 0.8.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The scores of the blocks grow with the square of the prompt. The attention over 512 blocks costs each row the same, but each row gathers 2 MB of codes for each attention block, 43 GB for a chunk of 2,048 rows and ten blocks (arithmetic) |
| Mechanism, scores | The exact scores run on the ALUs in FP32, 16 sums for each head. The matrix units take BF16 queries, and a bound on the rounding leaves few blocks open, whose exact scores follow |
| Mechanism, attention | Neighboring rows choose nearly the same blocks. A joined list reads each of them once for two or four rows. The matrix units also take 32 rows of queries and not eight, and the scores and weights stay in the memory of a threadgroup |
| Prediction | `near_blocks` removes more than half of the scores and the choice. A joined list of four rows gains if it has fewer than about 1,500 blocks |
| Control | The present kernels in the same process |
| Inputs | `long.txt` of [QWEN4-43](qwen4-43.md), 32,000 and 99,000 tokens |
| Invariants | Every row has exactly the blocks of the exact scores, and sees no other. The sums of the attention are added in another order, so they agree within the limit of the prompt pass and not bit for bit |
| Falsifier | The whole prompt gains less than the spread between `best` and `again` |
| Decision | A form joins `Forms::BEST` where the whole prompt gains |

**How Splash does it** (`4250b866`). It pools the index keys and writes a mask of each row's blocks (`runtime/model/Qwen4ExpTarget.cpp:429-500`). Four rows share a list, each entry a block with a bit for each row (`runtime/metal/abi/PagedAttention.h:71-100`). A threadgroup scores 128 tokens at a time, weighs them against the largest score so far, and adds the values (`runtime/metal/kernels/common/sparse_chunk_tile.h`). LWIE takes the shared list and the running reference from it. LWIE's own parts are the near scores with a bound, and the choice in the same kernel.

**Another cost of the values.** Values lie by dimension in pages of 32 tokens. A chosen block has four of those 32, so its values are an eighth of each cache line that they touch (arithmetic). Joined lists share those lines among rows. Values stored in fours avoid the waste. The dense attention reads whole pages, but only of the first 2,051 tokens, so a second copy of those serves it.

## Evidence

- Code: [choice_units.metal](../../modules/apple-m5-pro/qwen4/compute/src/attention/choice_units.metal), [shared.metal](../../modules/apple-m5-pro/qwen4/compute/src/prompt/shared.metal), [attention.rs](../../modules/apple-m5-pro/qwen4/compute/src/prompt/attention.rs), and the switches `near_blocks`, `pair_lists` and `four_lists`. The kernel over joined lists left the code: [QWEN4-80](qwen4-80.md) has a faster one
- In the emulation of the device, the near form lists the blocks of the scalar scores for histories of 2,064 to 33,001 tokens, with groups of equal scores across the last place. 220 of 8,192 blocks a row need an exact score with made keys
- There, rows over joined lists of one, two and four rows have the lists of the exact choice, and differ from plain steps by an rms of 1.7e-3, as the present kernels do
- On the small model past 2,051 tokens, the new forms leave as many rows over the limit as the present ones, 1 of 15
- On the Mac mini, at `611f25b4`, the tests of the near choice pass. The first 32,000 tokens of the prompt took these times, one visit each. Two visits of one arm have differed by up to 3.8%, so the gain of `near_blocks` alone is within that spread. The stages below show where it comes from

  | Arm | First token, ms | Blocks a list |
  | --- | ---: | ---: |
  | `best` before `near_blocks` | 18,276 | |
  | with `near_blocks` | **17,645** | |
  | with `near_blocks` and `pair_lists` | 19,463 | 690 |
  | with `near_blocks` and `four_lists` | 20,875 | 910 |

- With `near_blocks` the scores of the blocks take 82 ms of a prompt of 32,000 tokens, and 939 before. Their choice, which now has the exact scores, takes 210
- The stages of the attention with `near_blocks`, ms for the whole prompt:

  | Tokens | Products | Store | Scores of blocks | Choice | Scores | Weights | Values |
  | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 4,000 | 126 | 9 | 2 | 6 | 50 | 24 | 100 |
  | 32,000 | 1,038 | 76 | 82 | 210 | 550 | 248 | 1,405 |

- A chunk of 2,048 rows in the ten attention blocks, alone, at `ab137b27`, with made inputs. GPU time in ms, the median of two visits, which differ by 1.2 ms at most in the arms without joined lists. The arm in fours read the codes of other places, because the store still wrote pages

  | Arm | 4,098 tokens | 32,000 | 129,000 |
  | --- | ---: | ---: | ---: |
  | Exact scores, a list for each row | 167.0 | 345.3 | 834.3 |
  | Near scores | 155.9 | 262.0 | 436.8 |
  | Near scores, values in fours | 156.2 | **187.4** | **318.9** |
  | Near scores, joined lists of 1 row | 440.0 | 547.9 | 698.5 |
  | Near scores, joined lists of 2 rows | 253.3 | 397.7 | 586.9 |
  | Near scores, joined lists of 4 rows | 286.2 | 516.8 | 770.2 |
  | The choice alone, exact | 15.9 | 117.9 | 533.3 |
  | The choice alone, near | 6.7 | 33.7 | 139.9 |
  | The near scores in it | 1.3 | 9.2 | 44.8 |

- **Missing.** The whole prompt with the values stored in fours, and `near_blocks` against the exact scores at 99,000 tokens and more

## Conclusion so far

- `near_blocks` is in `Forms::BEST`: 3.4% less time to the first token at 32,000 tokens.
- `pair_lists` and `four_lists` lose there by 10% and 18%, although a list of four rows has 910 blocks and not 2,048. The prediction of a gain below 1,500 blocks was wrong. A joined list for one row takes 2.1 times as long as the kernels apart at 32,000 tokens, so the kernel itself is slow, and not only its lists. Both stay as switches, off. [QWEN4-80](qwen4-80.md) found the kernel itself slow: joined lists of two rows win with another one.
- Values stored in fours take 75 ms off a chunk at 32,000 tokens and 118 ms at 129,000. The store writes them so, with a copy in pages for the first 2,080 tokens.
- The rest of the near choice, 95 of 140 ms at 129,000 tokens, is `lwie_choice_settle`. It is the next part to shorten.

## History

- 2026-12-25 · Opened before the first run, with the kernels proved in the emulation.
- 2026-12-25 · First times on the Mac mini. `near_blocks` becomes the default, and the joined lists lose.
- 2026-12-25 · Each step alone. The values move to an order in fours.

## Next step

Time whole prompts of 4,000 and 32,000 tokens, and plain steps and trees at 1,000 to 128,000 tokens, with the values stored in fours against the commit before.
