# QWEN4-96 · Which of the forms that are still off make a Qwen4 reply faster?

**Status.** Confirmed · **Stage.** Two forms on where they win, the wider tiles out · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, passes of 1 to 16 rows, up to 129,000 tokens · **Opened.** 2026-12-28

## Reason

Several forms were written beside the first version and never timed under [the steady testbed](../../benchmarks/steady.md). At 100,000 and 129,000 tokens the ranges of LWIE's and Splash's rates still overlap, so forms for long contexts come first.

## Explanation

| Field | Record |
| --- | --- |
| Observation | At 97,000 tokens the scores of the token blocks cost 0.6 ms of a pass of one row and 1.7 of one of 8 (#258). PR 253 chooses the same blocks in a prompt with fewer reads |
| Mechanism | The sifted kernels score every block with one byte a value and only the near ones exactly. The other forms do the same work in less code or with fewer reads |
| Prediction | See the table |
| Control | The present form, in the same process and in mirrored order |
| Inputs | One long text at 8,000 to 129,000 tokens, three texts of about 2,000 tokens |
| Invariants | The same bits, except for the wide tiles, which round in another way. Every way to score blocks chooses the same ones |
| Falsifier | The gain is not above the difference of two equal arms, or one number of rows loses |
| Measurement | Time of whole passes, missing experts, footprint, swap |
| Decision | A form that wins goes on, for the lengths and numbers of rows where it wins |

| Form | Acts at | Expected gain, *not measured* |
| --- | --- | --- |
| `Scoring::Sifted` in the passes of a reply (#258), also with products of 4 rows in place of 8 | Long contexts, perhaps from 24,000 tokens | 1.5% to 3.5% of a pass at 97,000 to 129,000 tokens |
| `Options::prime` with a cold store | The first steps after a prompt | Up to 1% of a reply |
| `Recurrent::short` | Every pass | At most 0.1 ms, 0.6% |
| `expert_step::Options::wide_tiles` | 9 to 16 rows | 0.5 to 1 ms of 24. Such passes are 1% to 6% of the cycles, 18% in replies that copy text |
| Near scores for 6 rows only past 48,000 tokens | 6 and 7 rows at 24,000 to 48,000 tokens | 0.2 ms of 22 |

## Evidence

- Code: [the choice of blocks](../../modules/apple-m5-pro/qwen4/compute/src/attention/choice_sift.metal), [the recurrent step](../../modules/apple-m5-pro/qwen4/compute/src/recurrent.metal), [the prepared experts](../../modules/apple-m5-pro/qwen4/compute/src/engine/device/prompt.rs). Programs: `long_context --scorings`, `plain_step prime --cold`
- **Left out.** Kernels for 3, 5, 6 and 12 rows (#139): with the present products a third row costs 1.1 ms, no more than its neighbors, and those kernels act on at most 0.05 ms. Reading experts ahead (#107): at most 8 ms in a whole reply with the saved uses, and 13 to 22 wrong reads for each right one in long contexts. A mix that norms first (#130): it lost in whole passes. A kernel inside the product that feeds it (#162): no form of it is written
- **Beside this entry.** The image model's empty room lent to the experts needs only the settings `image_reserve` and `short_saving`. It was timed with the smaller store of #190, in two processes: 1.5% more tokens a second at 100,030 tokens of code and 1.2% at 110,167 of prose, level up to 32,033. The peak rose from 19.25 to 19.86 and 19.99 GB, and one process reached 20.042, over the ceiling of 20.03. So it stays off. The table is in the report of [the memory study](https://github.com/ddonofrio/lwie/blob/claude/project-thread-70h42t/benchmarks/results/qwen4-memory/README.md#below-splashs-at-every-length)
- **Missing.** Replies: only passes were timed

## Results

Mac mini, 2026-12-28, at `bcbafbfa` under the testbed. Every interval was accepted, swap did not grow, and the footprint was at most 18.86 GB. The device tests passed before.

**The choice of blocks.** Whole passes over the same tokens with every expert in memory, median of 24 places, each way twice at a place in mirrored order. *Less* is the median difference from the way that the engine took before, near or exact.

| Tokens | Rows | Exact ms | Near ms | Sifted, 8 rows a product | Sifted, 4 rows a product | Before | Less | Quarters |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 8,000 | 1 | **12.058** | 12.290 | 12.238 | 12.219 | Exact | | |
| 8,000 | 2 | **13.789** | 13.962 | 13.918 | 13.922 | Exact | | |
| 8,000 | 4 | **16.451** | 16.515 | 16.465 | 16.442 | Exact | | |
| 8,000 | 8 | **21.527** | 21.676 | 21.696 | 21.631 | Exact | | |
| 32,000 | 1 | **12.181** | 12.515 | 12.399 | 12.376 | Exact | | |
| 32,000 | 2 | **14.045** | 14.269 | 14.165 | 14.133 | Exact | | |
| 32,000 | 4 | 17.427 | 17.351 | 17.248 | **17.212** | Exact | 0.218 | 0.207 to 0.245 |
| 32,000 | 8 | 22.877 | 22.380 | **22.212** | 22.230 | Near | 0.147 | 0.131 to 0.172 |
| 97,000 | 1 | **12.507** | 13.049 | 12.646 | 12.629 | Exact | | |
| 97,000 | 2 | 14.707 | 14.776 | 14.407 | **14.376** | Exact | 0.320 | 0.309 to 0.327 |
| 97,000 | 4 | 18.399 | 18.027 | 17.625 | **17.691** | Near | 0.429 | 0.398 to 0.454 |
| 97,000 | 8 | 23.889 | 22.907 | **22.420** | 22.396 | Near | 0.466 | 0.432 to 0.481 |
| 129,000 | 1 | **12.596** | 13.218 | 12.721 | 12.693 | Exact | | |
| 129,000 | 2 | 14.930 | 15.077 | 14.573 | **14.538** | Exact | 0.397 | 0.381 to 0.410 |
| 129,000 | 4 | 18.642 | 18.170 | 17.672 | **17.646** | Near | 0.543 | 0.524 to 0.564 |
| 129,000 | 8 | 24.950 | 23.627 | **23.024** | 23.002 | Near | 0.592 | 0.567 to 0.615 |

- The bold way runs now. So a pass takes 2.0% to 3.0% less from 97,000 tokens on with 2 to 8 rows, and 1.3% and 0.7% less at 32,000 with 4 and 8. Products of 4 rows against 8: at 2 rows they took 0.02 to 0.04 ms less by either figure. At 4 rows the differences from the way before favor them by 0.02 to 0.04 ms, but the medians of the passes do not agree (0.066 ms more at 97,000 tokens), so the two are level there. At 8 rows they are within 0.03 ms. Passes of up to 4 rows take the products of 4.
- Alone, in ms for the ten blocks at 129,000 tokens and 8 rows: exact scores 2.51 and choice 0.32, sifted 0.53 and 0.31, attention 1.81 to 1.84. At 4 rows: 1.48 and 0.32, 0.49 and 0.31, 1.16 to 1.18.
- A row has 41% to 50% of its 512 blocks in common with the row before at 97,000 and 129,000 tokens, in the last attention block. That is no more than half, so one joined list for a pass gets no ticket.

**Experts prepared after a prompt** of 99,000 tokens, a new process for each arm, 256 steps: 14.551 ms a step and 4.76 reads with 64 tokens, 15.527 ms and 7.38 reads with none. One pair, so it shows only the size. The default stays at 64.

**The recurrent step in less code.** Three texts, 59 to 64 passes each, less device time than the usual code: 0.029, 0.021 and 0.021 ms at 4 rows with both quarters above zero, and -0.013 to -0.019 at 1 row and -0.091 to -0.109 at 16. Two equal arms differed by at most 0.006. **The rule fixed before the run would have left it out**, because it loses at two sizes. It is on for passes of exactly 4 rows, since the losses do not reach them and the bits are the same.

**The recurrent step in less code at the other sizes** ([figures](https://github.com/ddonofrio/lwie/issues/267#issuecomment-8193596167), 29 December, the same program, three texts, 64 passes each). Less device time than the usual code, in ms:

| Rows | Text 0 | Text 1 | Text 2 | Two equal arms, over the texts |
| ---: | ---: | ---: | ---: | --- |
| 2 | 0.004 | 0.012 | 0.000 | 0.000 to 0.002 |
| 3 | 0.026 | 0.036 | 0.023 | -0.011 to 0.001 |
| 5 | 0.018 | 0.022 | 0.014 | -0.004 to 0.004 |
| 6 | 0.015 | 0.022 | 0.019 | 0.001 to 0.003 |
| 7 | 0.007 | 0.011 | 0.005 | -0.004 to 0.003 |
| 8 | 0.003 | 0.007 | 0.001 | -0.001 to 0.003 |

It gains at 3, 5 and 6 rows. At 7 the difference is inside the noise of the run, 0.011 ms, and nothing is lost, so it is on for 3 to 7 rows. 2 and 8 rows are level and keep the usual code. [An independent review](https://github.com/ddonofrio/lwie/issues/267#issuecomment-8194343116) agrees.

**The wider expert tiles** lost 0.141, 0.162 and 0.124 ms at 16 rows. They are out. Their code is in `bcbafbfa`, with `verify_pass undecided`, which timed both.

## History

- 2026-12-28 · Opened. Timed the same day.
- 2026-12-28 · Replies [beside Splash](../../benchmarks/results/qwen4-long-conversation/README.md) with these forms on: with new text LWIE is faster at 100,000 and at 129,000 tokens, where the ranges had overlapped. The run does not tell what these forms add to it.
- 2026-12-29 · The recurrent step in less code timed at 2, 3 and 5 to 8 rows. It is on for 3 to 7.

## Next step

None planned. A joined list for the rows of a pass needs a new reason.
