# Prompts of Qwen4-35B-A3B in LWIE

> **Speeds on this page are provisional.** [Why](../README.md#speed-is-being-measured-again)

Measured on 25 December 2026 for [issue #91](https://github.com/ddonofrio/lwie/issues/91), on the Mac mini with M5 Pro and 24 GiB. [The prompt pass](../../../modules/apple-m5-pro/qwen4/prompt-pass.md) reads many tokens at once. [QWEN4-43](../../../.agents/investigations/qwen4-43.md) holds the investigation. The numbers come from the engine itself, without a server.

**Beside Splash in one session, LWIE is slower at 100,000 tokens: 45.5 s against 42.9. At 32,000 it takes 13.6 s against 12.5 and at 4,000 1.76 against 1.60, where four pairs do not settle the difference. Up to 1,024 tokens LWIE's median is about half of Splash's.** The later parts of this report hold the steps on the way, measured without Splash beside them.

## Beside Splash

First token in seconds, through the server of each engine, with the same client. Medians, and the lowest and highest visit in brackets. The prompts are source code, with one visit in each of four processes of each engine, in the order S L L S S L L S.

| Tokens | LWIE | Splash | LWIE less Splash, 95% interval |
| ---: | ---: | ---: | ---: |
| 4,000 | 1.757 (1.726 to 1.767) | 1.602 (1.592 to 1.863) | +0.155 (-0.119 to +0.293) |
| 32,000 | 13.619 (13.242 to 13.996) | 12.487 (12.337 to 14.339) | +1.133 (-0.596 to +2.010) |
| 100,000 | 45.515 (44.223 to 46.527) | 42.919 (41.843 to 44.331) | **+2.596 (+0.132 to +4.752)** |

- **No difference shown is not the same as equal.** LWIE's medians are 10% and 9% behind at 4,000 and 32,000 tokens. Four pairs cannot tell that from the spread of the processes.
- **LWIE ran at two levels.** Its first and third processes took 13.99 s for the prompt of 32,000 tokens, and the other two 13.24. The same two were the slower ones at 100,000. Splash's third process was slower as well, 14.34 s against 12.34 to 12.49. All three started right after a process of Splash, and no other process of this run is known to have. But in an earlier run, stopped after one pair, LWIE came after Splash and took 13.28 s. So the order is a lead and not a cause. LWIE's prompt pass takes no decision from a clock when it starts, by reading its code.
- LWIE's peak footprint was 19.24 GB, under the ceiling of 20.03, and Splash's 19.06. Swap did not grow.

Short prompts, in milliseconds, 16 visits each: four texts, two rounds, two processes, in the order S L L S.

| Tokens | LWIE | Splash |
| ---: | ---: | ---: |
| 64 | 172 (143 to 220) | 359 (94 to 507) |
| 256 | 283 (233 to 331) | 584 (535 to 695) |
| 1,024 | 500 (457 to 539) | 949 (877 to 1,005) |

At 64 tokens Splash's fastest visit, 94 ms, is under every visit of LWIE.

The run is of the joined tree `3faf4c52`: main at 0.37.0-alpha with pull requests that were still open, among them [182](https://github.com/ddonofrio/lwie/pull/182) for the attention of a prompt, and those of the draft, the speculation and the service. **Main alone has not run beside Splash.** Temperature 0, no reuse of prefixes, no file of expert uses. Splash is at `4250b866`, as its launch script loads it, with 6,614 slots in every process. This is not the series that decides [issue #95](https://github.com/ddonofrio/lwie/issues/95).

## By stage beside Splash's kernels

Where the time of a long prompt goes in each engine, in seconds. These are not one session. LWIE read 99,000 tokens of code on the joined tree `4ad31677`, which has [182](https://github.com/ddonofrio/lwie/pull/182), without a server, one visit, each stage timed apart. Splash's times are those of its own profile of [issue #44](https://github.com/ddonofrio/lwie/issues/44), 99,885 tokens of another text, where every kernel ran alone. So the table shows where to look and measures no lead.

| Part | LWIE, one visit | Splash, its profile |
| --- | ---: | ---: |
| Recurrent state | 5.67 | 2.11 |
| Router | 1.28 | at most 0.53 |
| Dense products: recurrent, attention, mixes, shared expert | 15.16 | 14.67 |
| Scores of the blocks of tokens | 0.86 | 0.72 |
| Choice of the blocks | 1.22 | 0.36 |
| Norms of the mixes | 2.14 | 2.73 |
| Routed experts, both products and the sum | 9.23 | 12.17, one chunk at a time |

- **Outside the table** lie 5.1 of LWIE's 40.7 s and 7.7 of the 41.0 s that Splash's kernels add up to. The attention over the chosen blocks takes 4.2 in LWIE and about 4.3 in Splash. In Splash another 3.1 load experts, which LWIE's stages do not show apart.
- **The recurrent state is the largest gap.** With `state_rounded`, which is off, the same prompt spent 2.22 s there.
- **Splash chooses the blocks by scores of rounded queries.** LWIE settles the open ones by exact scores after that.
- The whole prompt took 40.67 s in LWIE's engine, and 37.39 with `state_rounded` and a router that is not in main. That is another text and no server, so it does not replace the 45.5 s above.

## With the faster kernels

The kernels of issues 169 to 173 and 175. With them a prompt of 32,000 tokens took 15.8 s, 31% less than in [the first run](#the-first-run).

First token in milliseconds, two visits, with a text of code of 99,885 tokens cut at each length. The old kernels ran in the same process.

| Tokens | Commit | The first kernels | The faster ones | With `state_blocks` too | Splash |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,000 | `9d19f207` | 2,698 | 1,944 | 1,860 | about 1,400, one visit |
| 4,000 | `d5bed4d7` | 2,853 | 2,128 | 2,056 | |
| 32,000 | `9d19f207` | 22,872 | 15,729 | 15,205 | 12,560 |
| 32,000 | `d5bed4d7` | 22,916 | **15,762** | 15,379 | |
| 99,000 | `611f25b4` | 80,336 at `e14b793d`, with every stage timed apart | 52,409, one visit | | 40,820 at 100,000 |

- `d5bed4d7` has the kernels that are the default now. At `9d19f207` the router and the gates of the mixes had other forms, which changed no time that can be measured.
- **Runs differ more at 4,000 tokens**: the same first kernels took 2,692 to 2,853 ms in different runs. At `4a4eec6b` the new default took 1,925 ms there. The cause is not known, so compare only within a row.
- **Splash did not run beside these.** Its times include its server.
- Peak footprint 19.04 GB, under the ceiling of 20.03. Swap stayed flat.

### Predictions with the faster kernels

The same protocol as [below](#predictions), by the prompt route.

| | Same top token as Splash | Overlap of the odds |
| --- | ---: | ---: |
| *The mark* | 94.51% | 95.07% |
| The first kernels | 95.68% | 96.16% |
| **The default now**, `d5bed4d7` | 95.34% | 96.12% |
| The same with `router_staged`, `611f25b4` | 95.90% | 96.24% |
| The same with `state_blocks` and `router_staged`, `611f25b4` | 95.90% | 96.10% |
| The default now with `state_blocks`, `d5bed4d7` | 95.63% | 96.10% |

All pass. **A difference of half a point does not tell which of two forms is better.** `router_staged` moved the first line by 0.6 points, although its sums are no more exact than those of the default (mean error 1.03e-8 against 0.92e-8 in the unit test). Any other rounding moves some close choices.

### Where the time goes now

Device time in milliseconds, one visit at `611f25b4`, with a command for each stage.

| Stage | 4,000 before | now | 32,000 before | now |
| --- | ---: | ---: | ---: | ---: |
| Products of the recurrent blocks | 555 | 451 | 4,441 | 3,613 |
| Routed experts | 802 | 381 | 6,530 | 3,067 |
| Mixes | 381 | 294 | 3,041 | 2,368 |
| Attention, without its products | 198 | 183 | 2,604 | 2,279 |
| Recurrent step | 272 | 227 | 2,193 | 1,833 |
| Products of the attention | 142 | 126 | 1,146 | 1,038 |
| Router, choice and sort of the experts | 251 | 105 | 2,019 | 732 |
| Shared expert | 72 | 69 | 567 | 558 |
| Scores and choice of the blocks of tokens | 18 | 8 | 1,037 | 292 |
| N-gram stage and embedding | 16 | 24 | 121 | 190 |

[stages-forms.tsv](stages-forms.tsv) has every stage. **The products of the recurrent blocks are now the largest**, with 23% of the time.

### Each form

First token against the default at that commit, two visits but for the lists. [The prompt pass](../../../modules/apple-m5-pro/qwen4/prompt-pass.md#forms-and-their-times) says what each does.

| Form | Issue | Tokens | Change | Default |
| --- | --- | ---: | ---: | --- |
| `sort` and `router` | [173](https://github.com/ddonofrio/lwie/issues/173) | 4,000 | -5.9% | on |
| `router_staged` | 173 | 4,000 | 0.0% | out of the code |
| `experts` | [170](https://github.com/ddonofrio/lwie/issues/170) | 32,000 | -12.4% | on |
| `grouped` | 170 | 32,000 | -2.8%, one visit | on |
| `staged-48-2-subnormal` | [169](https://github.com/ddonofrio/lwie/issues/169) | 4,000 | -3.4% | on |
| `mixes` and `mixonce` | [175](https://github.com/ddonofrio/lwie/issues/175) | 4,000 | -4.1% | on |
| the same with the product down staged, before it gathered its outputs | 175 | 4,000 | -4.6% | level at 32,000 |
| `mixslices`, 256 rows | 175 | 4,000 | +17.1% | out of the code |
| `mixnormed`, `mixalone` | 175 | 4,000 | +0.5%, 0.0% | out of the code |
| `near_blocks` | [171](https://github.com/ddonofrio/lwie/issues/171) | 32,000 | -3.4%, one visit | on |
| `pair_lists` | 171 | 32,000 | +10.3%, one visit | off |
| `four_lists` | 171 | 32,000 | +18.3%, one visit | off |
| `state_sums` | [172](https://github.com/ddonofrio/lwie/issues/172) | 4,000 | -1.7% | on |
| `state_pairs` | 172 | 4,000 | -0.1% | off |
| `state_blocks` | 172 | 4,000 | -4.7% | off until the maintainer decides, because it changes a numerical condition |

### Attention in tiles

[Issue #177](https://github.com/ddonofrio/lwie/issues/177), at `6186c3a5`, which is main at `98f3030d` with this kernel. First token in milliseconds, mean of two mirrored visits in one process. [QWEN4-84](../../../.agents/investigations/qwen4-84.md) explains the forms.

| Tokens | Forms of main | `attention_tiles` with `pair_lists` | Change | with `split_lists` |
| ---: | ---: | ---: | ---: | ---: |
| 4,000 | 1,692 | **1,585** | -6.3% | 1,586 |
| 32,000 | 14,373 | **13,111** | -8.8% | 13,255 |

The fidelity gate by the prompt route passes: 95.43% of first choices against a mark of 94.51%, and 96.07% of the odds against 95.07%. Its texts have fewer than 2,051 tokens, so it does not run the lists of blocks. At 4,000 tokens the new default gives another first token than main, by a margin of 1.36. In a run on long texts the forms do no harm at 32,000 tokens: 95.70% of the first choices of replies with them and 95.39% without, against a mark of 94.59%. [Every visit](attention-tiles-main.tsv).

An earlier run, at `311643fb`, stored the values in runs of four tokens in every arm: [its visits](attention-tiles.tsv) and [its stages](attention-tiles-stages.tsv).

### The mixes over staged weights

Later, for [issue #175](https://github.com/ddonofrio/lwie/issues/175), at `5d11f61b`, which has the [faster dense products](../qwen4-prompt-products/README.md) already. Both products of a mix take the kernel of those products, and the small step after each runs inside it. Mean first token in milliseconds, all arms in one process:

| Tokens | Visits | Products in registers | Product down staged | **Both staged** | Change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 8 | 1,691.9 | 1,660.9 | **1,638.5** | -3.2% |
| 32,000 | 2 | 14,084 | 13,838 | **13,660** | -3.0% |

- Both staged was the fastest in every visit. Two equal arms differed by 2.7 ms at 4,000 tokens and by 59 at 32,000.
- **The mixes now take 243 ms of a prompt of 4,000 tokens**, against 292 in the same run and 381 at first: 88 for the norm, 73 for the product down and 81 for the product up.
- **The results keep every bit.** At `42195079` no captured row and no score of the four reference texts differs from those with products in registers. The fidelity gate passes with 95.34% of first choices and 96.12% of odds.
- Peak footprint 19.04 GB. Swap stayed at 1,007 MB.
- [mixes.tsv](mixes.tsv) has the first round, with the arms that lost: 64 rows at a time, other sizes in registers, and the norm in turns with the products.

## The first run

The rest is from commit `e14b793d`, whose kernels are those of [pull request 118](https://github.com/ddonofrio/lwie/pull/118).

**The pass keeps the predictions of the model, but it read a prompt about half as fast as Splash. The device computed for more than 99% of the time, so the cause was in the kernels.**

## Predictions

The four texts of [the fidelity protocol](../../qwen4-fidelity.md), 4,096 scored positions. Each text is read as a prompt in chunks. The texts have about 1,000 tokens, so **this says nothing about contexts past 2,051 tokens**. [Another report](../qwen4-long-context/README.md) does.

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

Main alone beside Splash with more pairs, the cause of the two levels, a prompt of 100,000 tokens without the marks, the n-gram reads alone, and priming in a cold store.

## How to repeat

`plain_step MODEL prompt TEXT --tokens 4000,32000 --arms first,best,+state_blocks,stages --visits 2`, with TEXT the tokens of `code-100k` of [the baseline](../qwen4-splash-baseline/README.md) in its chat template. `first` has the first kernels. `plain_step MODEL score sequences.txt OUT --chunks` writes the rows for [fidelity.py](../../fidelity.py).
