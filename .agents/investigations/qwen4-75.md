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

- Code: [choice_units.metal](../../modules/apple-m5-pro/qwen4/compute/src/attention/choice_units.metal), [shared.metal](../../modules/apple-m5-pro/qwen4/compute/src/prompt/shared.metal), [attention.rs](../../modules/apple-m5-pro/qwen4/compute/src/prompt/attention.rs), and the switches `near_blocks`, `pair_lists` and `four_lists`. The kernel over joined lists left the code: [QWEN4-84](qwen4-84.md) has a faster one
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

- Whole prompts of `long.txt` with the values stored in fours and the shorter `lwie_choice_settle` (`1840c330`), against main (`72699d78`), in the order main, branch, branch, main. First token in ms:

  | Tokens | Main | Branch |
  | ---: | ---: | ---: |
  | 4,000 | 1,901, 1,896 | 1,902, 1,937 |
  | 32,000 | 15,819, 15,949 | 16,426, 16,038 |
  | 99,000 | 52,030 | 51,205 |

- The stages of the same two programs at 32,000 tokens, in ms, two visits each. The branch had 6 expert slots fewer, which the second copy of the first values takes. That left one chunk of 32 slots fewer while the prompt ran, and it read 6,744 experts and not 6,620

  | Stage | Main | Branch |
  | --- | ---: | ---: |
  | Values | 1,412, 1,415 | 1,191, 1,201 |
  | Choice of blocks | 208, 211 | 190, 192 |
  | Scores of blocks | 83, 83 | 97, 98 |

- The attention of a pass past 2,051 tokens in registers, alone, with made inputs. GPU time in ms for one row, in pages (`ab137b27`) and in fours (`1840c330`), in two sessions: 0.56 and 0.64 at 4,000 tokens, 0.79 and 0.71 at 32,000, 0.82 and 0.74 at 128,000
- The near scores in a pass, with the shorter `lwie_choice_settle`. Difference in ms of the whole attention from the exact scores, both with one query head in a group:

  | Tokens | 1 row | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
  | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 4,000 | +0.14 | +0.15 | +0.15 | +0.11 | +0.07 | +0.03 | +0.11 | −0.09 |
  | 32,000 | +0.32 | +0.26 | +0.19 | +0.13 | −0.15 | −0.55 | −0.72 | −0.79 |
  | 128,000 | +0.64 | +0.26 | +0.12 | −0.47 | −0.78 | −1.30 | −2.14 | −3.04 |

- Passes of a real text past 32,000 tokens, main (`afc3e83d`) and `d1207240`, with near scores from 6 rows on. Median ms of 64 passes, four visits each, two of them after the store had been filled by the first text. The passes missed the same experts in both

  | Rows | Main | Near scores |
  | ---: | ---: | ---: |
  | 1 | 13.14, 13.20, 13.11, 13.16 | 13.13, 13.24, 13.11, 13.10 |
  | 8 | 24.86, 24.86, 25.02, 24.57 | **24.44, 24.19, 24.35, 24.25** |

- The attention kernel of [issue #177](https://github.com/ddonofrio/lwie/issues/177) over values in pages (`1e110f63`) and in fours (`309c1120`, which has the second copy, the smaller plan and the shorter settle). First token of `long.txt` in ms, mirrored visits:

  | Tokens | Pages | Fours | Means |
  | ---: | ---: | ---: | ---: |
  | 4,000 | 1,596, 1,621 | 1,619, 1,667 | +2.2% |
  | 32,000 | 13,850, 13,622 | 13,972, 13,707 | +0.8% |
  | 99,000 | 42,632, 42,573 | 42,492, 41,520 | −1.4% |

- Values in fours only past the first 4,096 tokens, over the kernel of issue #177, against the same program with every value in pages. The store has the same slots in both. First token of `long.txt` in ms, mirrored visits, a process each:

  | Tokens | Pages | Fours after the first extent | Means |
  | ---: | ---: | ---: | ---: |
  | 32,000 | 12,334, 13,101 | 13,078, 13,261 | +3.5% |
  | 99,000 | 40,558, 40,315 | 41,151, 39,794 | +0.1% |

- Passes of a real text, mean of the medians of 48 passes in four visits, in ms. *Exact* is the program in pages with exact scores in every pass. All three miss the same experts. At 24,000 tokens passes of 4 rows are the same program in pages and exact, so their difference shows the noise

  | Tokens | Rows | Pages, near scores by the limits of `891e4baf` | Exact | Fours after the first extent |
  | ---: | ---: | ---: | ---: | ---: |
  | 24,000 | 4 | 18.83 | 18.82 | 18.80 |
  | 24,000 | 6 | 22.26 | **22.08** | 22.30 |
  | 97,000 | 4 | **20.54** | 20.91 | 20.29 |
  | 97,000 | 6 | **25.91** | 26.58 | 25.84 |

- **The GPU clock was not controlled** in any of these times. Later runs on the same machine showed that it falls under sustained work and recovers with rest: the same prompt of 32,000 tokens took 12.6 s after 180 s of rest and 14.2 to 15.0 right after another process. What that does to the last two tables:
  - The first prompt in pages at 32,000 tokens, 12,334 ms, followed a rest and the other three followed a process. Without it the two orders are level, 13,101 against 13,078 and 13,261
  - The processes of the passes ran without rests in the order pages, exact, fours, fours, exact, pages, so a steady drift falls on all arms alike. In the same processes the near scores lose at 24,000 tokens and win at 97,000, and a clock that scales every time cannot change the sign. At 24,000 tokens passes of 4 rows, the same program in both, differ by up to 0.11 ms in a visit. Of the four differences at 6 rows, 0.08 to 0.39 ms, two are no larger than that. The loss there is therefore small and weakly shown, and the gains at 97,000 tokens, 0.17 to 0.94 ms, are not explained by the order

- **Missing.** Times with the clock controlled. Passes of 6 rows between 24,000 and 97,000 tokens and of 8 rows under 32,000 on a real text, and `near_blocks` against the exact scores at 99,000 tokens and more

## Conclusion so far

- `near_blocks` is in `Forms::BEST`: 3.4% less time to the first token at 32,000 tokens.
- `pair_lists` and `four_lists` lose there by 10% and 18%, although a list of four rows has 910 blocks and not 2,048. The prediction of a gain below 1,500 blocks was wrong. A joined list for one row takes 2.1 times as long as the kernels apart at 32,000 tokens, so the kernel itself is slow, and not only its lists. Both stay as switches, off. [QWEN4-84](qwen4-84.md) has a faster kernel, with which joined lists of two rows win.
- Made inputs show too large a gain for values stored in fours: 28% of the attention of a chunk at 32,000 tokens. On the real text the stage of the values takes 15% less there, 0.22 of 16 s. A likely cause, not measured, is that real rows choose blocks that lie side by side, so pages waste less of each cache line.
- Values in fours with a second copy of the first ones lose at 4,000 and 32,000 tokens and win at 99,000, so they stay out. At 32,000 the slots of the second copy cost more experts, and the kernel of issue #177 reads fewer blocks twice, so the order gains nothing there. At 99,000 one of the two visits carries most of the gain.
- The plan now counts for the choice of blocks only what a pass needs, 5.1 MB less, since a prompt borrows its own room from the store. That gives three expert slots more.
- A pass takes near scores from 8 rows on past 32,000 tokens, from 6 past 48,000 and from 4 past 96,000. On the real text they take 2.1% off passes of 8 rows past 32,000 tokens, 1.8% off 4 rows at 97,000 and 2.5% off 6 rows there. The first limit for 6 rows, 24,000 tokens, was probably too low: near scores cost 0.19 ms more there on average, more in all four visits, with the clock not controlled. A line between the two lengths crosses zero near 40,000 tokens (arithmetic), and the limit stands a little above it.
- Values in fours after the first extent lose no slot and leave short texts alone, but whole prompts do not gain: they are level at 99,000 tokens, and at 32,000 once the visit after a rest is left out. Passes of 4 rows at 97,000 tokens gain 0.25 ms in all four visits, and those of 6 rows vary more than they gain. The order stays in pages.
- `lwie_choice_settle` was 95 of the 140 ms of the near choice at 129,000 tokens with made inputs. It now passes over words of blocks that cannot be among the 512, which takes 9% off the stage at 32,000 tokens of the real text.

## History

- 2026-12-25 · Opened before the first run, with the kernels proved in the emulation.
- 2026-12-25 · First times on the Mac mini. `near_blocks` becomes the default, and the joined lists lose.
- 2026-12-25 · Each step alone. The values move to an order in fours.
- 2026-12-25 · Whole prompts gain far less than the made inputs. They go back to pages. The plan is smaller, and passes choose their scores.
- 2026-12-25 · Passes of 8 rows of a real text gain 2.1%. Values in fours lose up to 32,000 tokens under the kernel of issue #177.
- 2026-12-25 · Values in fours after the first extent do not make prompts faster. Real passes confirm the limit for 4 rows and move the one for 6 rows up.
- 2026-12-25 · The GPU clock turns out to depend on the work before a run. The order of the arms does not explain the limits, but it does explain most of the loss of the fours at 32,000 tokens.

## Next step

Time near against exact scores again on the [steady testbed](../../benchmarks/steady.md), with [scorings.py](../../benchmarks/results/qwen4-long-context/scorings.py): both ways on the same tokens inside one process, 4, 6 and 8 rows at six lengths from 24,000 to 97,000 tokens. The limits of `scoring_for` follow from that run.

Two more ideas are open. A form of `lwie_choice_near` for prompts alone could leave out the peaks, which cost a prompt 14 ms at 32,000 tokens and save it 18 in the choice. And the order in fours could be taken up again if both orders can take turns in one process, because separate processes differ by more than the gain looked for.
