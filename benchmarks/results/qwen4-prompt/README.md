# Prompts of Qwen4-35B-A3B in LWIE

Measured on 25 December 2026 for [issue #91](https://github.com/ddonofrio/lwie/issues/91), on the Mac mini with M5 Pro and 24 GiB. [The prompt pass](../../../modules/apple-m5-pro/qwen4/prompt-pass.md) reads many tokens at once. [QWEN4-43](../../../.agents/investigations/qwen4-43.md) holds the investigation. The numbers come from commit `e14b793d`, whose kernels are those of [pull request 118](https://github.com/ddonofrio/lwie/pull/118), and from the engine itself, without a server.

**The pass keeps the predictions of the model, but it reads a prompt about half as fast as Splash. The device computes for more than 99% of the time, so the cause is in the kernels.**

## Predictions

The four texts of [the fidelity protocol](../../qwen4-fidelity.md), 4,096 scored positions. Each text is read as a prompt in chunks. The texts have about 1,000 tokens, so **this says nothing about contexts past 2,051 tokens**.

| | Same top token as Splash | Overlap of the odds |
| --- | ---: | ---: |
| All | 95.68% | 96.16% |
| *The mark, 98% of Splash's agreement with itself* | 94.51% | 95.07% |
| Code | 97.22% | 97.94% |
| Prose | 94.14% | 94.38% |

It passes. Prose alone is below the mark, as with [the plain step](../qwen4-plain-step/README.md#predictions).

## Time to the first token

A text of code of 99,885 tokens, cut at each length. Means, in milliseconds.

| Tokens | LWIE | Visits | Splash |
| ---: | ---: | ---: | ---: |
| 40 | 122 | 3 | |
| 64 | 155 | 3 | |
| 128 | 209 | 3 | |
| 256 | 271 | 3 | |
| 512 | 425 | 3 | |
| 1,000 | 732 | 3 | |
| 2,048 | 1,361 | 3 | |
| 4,000 | 2,692 | 2 | about 1,400, one visit |
| 8,000 | 5,525 | 2 | |
| 32,000 | 23,312 | 2 | 12,560 |
| 99,000 | 80,336, with every stage timed apart | 1 | 40,820 at 100,000 |

**Splash did not run beside these.** Its times include its server and come from other sessions: [the baseline](../qwen4-splash-baseline/README.md) and, at 4,000 tokens, a trial of [issue #95](https://github.com/ddonofrio/lwie/issues/95).

- **The pass is faster than plain steps at every length from 40 tokens up**: 122 ms against 484 at 40, and 1.4 s against 25.7 at 2,048.
- **Peak footprint 19.0 GB**, under the ceiling of 20.03. Swap stayed flat.
- **The SSD does not hold it up.** The device was idle for 0.7 ms of the pass at 4,000 tokens and 5 ms at 32,000.

## Where the time goes

The arm `stages` ends a command after each stage. That costs 2% of the time at 4,000 and 32,000 tokens. Device time in milliseconds, and for each 1,000 tokens:

| Stage | 4,000 | 32,000 | 99,000 | per 1,000 at 4,000 | at 32,000 | at 99,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Routed experts | 802 | 6,530 | 20,218 | 200 | 204 | 204 |
| Products of the recurrent blocks | 555 | 4,441 | 13,430 | 139 | 139 | 136 |
| Mixes | 381 | 3,041 | 9,333 | 95 | 95 | 94 |
| Recurrent step | 272 | 2,193 | 6,735 | 68 | 69 | 68 |
| Router, choice and sort of the experts | 251 | 2,019 | 6,228 | 63 | 63 | 63 |
| Attention, without its products | 198 | 2,604 | 9,174 | 50 | 81 | 93 |
| Products of the attention | 142 | 1,146 | 3,496 | 36 | 36 | 35 |
| Shared expert | 72 | 567 | 1,751 | 18 | 18 | 18 |
| Scores and choice of the blocks of tokens | 18 | 1,037 | 9,353 | 4 | 32 | 94 |
| N-gram stage and embedding | 16 | 121 | 372 | 4 | 4 | 4 |

[stages.tsv](stages.tsv) has every stage. Three things stand out:

- **Small kernels take as much as large products.** The router takes 148 ms at 4,000 tokens, the sort of the routes 98 on a single threadgroup, and the chain of the recurrent step 221 on 32 of them.
- **Only the attention and the choice of its blocks grow with the context.** At 99,000 tokens they take 18.5 s of the 80.
- **Everything else costs the same for each token**, and that is where most of the gap to Splash lies.

Issues [169](https://github.com/ddonofrio/lwie/issues/169) to [173](https://github.com/ddonofrio/lwie/issues/173) and [175](https://github.com/ddonofrio/lwie/issues/175) work on the stages.

## Forms of the pass

At 8,000 tokens, two visits. Each arm changes one thing.

| Arm | First token | Experts read | Working memory |
| --- | ---: | ---: | ---: |
| Chunks of 4,096 rows, two a group | 5,474 ms | 2.66 GB | 1,125 MB |
| **As it is:** chunks of 2,048, four a group, a decode for 64 rows, three rooms | 5,525 ms | 2.66 GB | 895 MB |
| The same again | 5,531 ms | 2.66 GB | 895 MB |
| Two chunks a group | 5,534 ms | 5.32 GB | 696 MB |
| One chunk a group | 5,540 ms | 10.63 GB | 597 MB |
| Two rooms | 5,545 ms | 2.66 GB | 839 MB |
| Four rooms | 5,559 ms | 2.66 GB | 951 MB |
| A decode for 32 rows | 5,772 ms | 2.66 GB | 895 MB |
| Chunks of 1,024 rows, eight a group | 5,950 ms | 2.66 GB | 787 MB |

At 4,000 tokens, three visits: 2,689 ms as it is, 3,321 with a decode for 128 rows, and 3,056 when the experts are read after the routes and not ahead.

- **Chunks of 4,096 rows gain 0.9%** and take 230 MB more from the expert store. They are open until a run at longer prompts, which the store feels more.
- **The other present choices win.** Smaller groups cost little here, only because the device never waits for the SSD. Faster kernels may change that.
- **Reading by the routes loses to reading ahead only from about 1,000 tokens up.** At 40 tokens it takes 122 ms against 300. The switch at 512 rows stands: 425 ms against 443 there.

## Experts of the last tokens

`prime` keeps the experts of the last tokens in the store. Four texts, three visits, 256 steps after each prompt of 800 tokens:

| Tokens kept | First token | A step | Experts read a step |
| --- | ---: | ---: | ---: |
| None | 601.0 ms | 12.24 ms | 0.00 |
| 16 | 605.8 ms | 12.24 ms | 0.01 |
| 64 | 609.7 ms | 12.33 ms | 0.12 |
| 64, read again from the SSD | 638.0 ms | 12.41 ms | 0.26 |
| 256 | 632.7 ms | 12.65 ms | 0.63 |

**This run cannot say whether it helps.** The store already held what the four texts use, so the control missed no expert. It shows only the cost in that case, and the option stays off. The first reply of a process, or one about something new, is the case to measure.

## What is missing

Fidelity past 2,051 tokens, the pass beside Splash in one session, a prompt of 100,000 tokens without the marks, the n-gram reads alone, and priming in a cold store.

## How to repeat

`plain_step MODEL prompt TEXT --tokens 4000,32000 --arms best,stages --visits 2`, with TEXT the tokens of `code-100k` of [the baseline](../qwen4-splash-baseline/README.md) in its chat template. `plain_step MODEL score sequences.txt OUT --chunks` writes the rows for [fidelity.py](../../fidelity.py).
