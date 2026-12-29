# Qwen4 after prompts of 8,000 and 32,000 tokens

> **Speeds on this page are provisional.** [Why](../README.md#speed-is-being-measured-again)

Measured on 25 December 2026 for [issue #92](https://github.com/ddonofrio/lwie/issues/92), on the Mac mini with M5 Pro and 24 GiB. Past 2,051 tokens each row attends to its own best 512 blocks of four tokens, and nothing there had been compared with the real model.

- **Replies pass after 8,000 and 32,000 tokens.** Over [12 replies after 32,000 tokens](#the-longer-run-at-32000-tokens), 95.70% of the first choices equal Splash's, against a mark of 94.59%. The rows of the prompt pass too, with 95.40%.
- **A first run of four texts was too small to tell.** There the replies passed at 32,000 tokens by 0.14 points and the prompt's own rows missed by 0.28, and one text decided both.
- **The attention of #182 does no harm there.** Whether `state_rounded` costs up to 0.8 points in replies stays open.
- **The joined engine of 25 December passes too**, on short and on long texts, and [`state_joined` does no harm](#the-joined-engine-and-state_joined).
- **A pass of one row takes 13.8 ms at 97,000 tokens**, against 12.5 to 13.0 at the start. The process stays at 18.8 GB.

The measured tree is commit `5dceb40c` of [PR #150](https://github.com/ddonofrio/lwie/pull/150): main at `98f3030d` with the forms of a prompt from #181 (`router_two`), #182 (`attention_tiles` and `pair_lists`) and issue #172 (`state_rounded`, off). It is not main, and the arms below need those changes. The forms of #182 came to main later with one difference: their pairs of rows begin at even positions, whatever the cuts of the prompt. That form was not measured here.

## The first run

Four texts at each length, half code and half prose, with 1,024 scored tokens after the prompt: 4,096 positions. Splash reads the prompt and decodes the rest in passes of 8 rows, and so does LWIE. **The mark** is 98% of Splash's agreement with itself when it starts again every 256 tokens. One count at or over it is enough, as in [the fidelity protocol](../../qwen4-fidelity.md). It was fixed before the run.

| Same first choice / overlap of the odds | 8,000 tokens | 32,000 tokens |
| --- | ---: | ---: |
| Splash with itself | 97.19% / 97.30% | 95.95% / 95.85% |
| *The mark* | 95.25% / 95.36% | 94.03% / 93.93% |
| **Replies**, `base` | 95.53% / 96.07% | 94.17% / 94.01% |
| with `state_rounded` | 96.12% / 96.11% | 94.34% / 94.10% |
| without `attention_tiles` and `pair_lists` | 96.04% / 96.08% | 94.34% / 94.09% |
| with `split_lists` | 95.92% / 96.08% | **93.95% / 93.83%, fails** |
| with the first kernels of every stage | 95.65% / 95.97% | 94.04% / 94.10% |
| **Rows of the prompt pass**, `base` | 96.12% / 96.13% | **93.75% / 93.88%, fails** |
| with `state_rounded` | 95.95% / 96.13% | **93.65% / 93.93%, fails** |
| without `attention_tiles` and `pair_lists` | 95.70% / 96.06% | 94.09% / 94.13% |

The rows of the prompt pass were not scored with the first kernels. [fidelity.tsv](fidelity.tsv) has every text.

**No form of the prompt changes the replies measurably.** Differences from `base` over both lengths, 8,192 positions, with 95% intervals:

| Arm | First choices, points | Odds, points |
| --- | ---: | ---: |
| `state_rounded` | +0.38 (-0.04 to +0.79) | +0.06 (-0.11 to +0.23) |
| Without `attention_tiles` and `pair_lists` | +0.34 (-0.15 to +0.83) | +0.04 (-0.15 to +0.24) |
| `split_lists` | +0.09 (-0.37 to +0.51) | -0.09 (-0.25 to +0.06) |
| First kernels | +0.00 (-0.43 to +0.44) | -0.01 (-0.18 to +0.16) |

**The lower figures at 32,000 tokens come from one text.** `code-rust`, source code from a prompt, which only the longer set has, gives 88.38% for LWIE and 92.68% for Splash with itself. The other three texts score the same tokens at both lengths, after more context. There the replies change by +0.35 points (-0.31 to +1.05) from 8,000 to 32,000 tokens, over three arms, and Splash with itself by -0.16. So on these three texts a fall of more than about 0.3 points in the replies is excluded, and none shows.

**The mark is stricter than 98%.** Both routes of Splash read the first 256 scored tokens of each text the same way and agree there fully. This was noticed after the run, so the figures above stay the main ones, and it does not rescue the prompt's rows. Leaving those tokens out would be a change of the protocol, for every gate and before a run. On the other 768 tokens of each text at 32,000, the replies have 94.11% / 93.90%, Splash with itself 94.60% / 94.47%, and 98% of that is 92.70% / 92.58%. The rows of the prompt pass have 93.68% / 93.76% there.

**The intervals cover these texts and no others.** They come from drawing runs of 64 neighboring positions, in pairs: both arms at the same positions.

## Why the prompt's own rows were lower

[look.py](look.py) compares three arms of the prompt pass with the same three as replies, position by position. This too was chosen after the run.

| Prompt rows less replies, points | First choices | Odds |
| --- | ---: | ---: |
| 8,000 tokens | +0.02 (-0.22 to +0.28) | +0.02 (-0.10 to +0.13) |
| 32,000 tokens | -0.45 (-0.85 to -0.06) | -0.09 (-0.28 to +0.09) |
| Both | -0.21 (-0.46 to +0.03) | -0.04 (-0.15 to +0.07) |

- **The difference is small and may be chance.** At 32,000 tokens it is about 18 first choices of 4,096. Its interval leaves zero out narrowly, one of many that were looked at, and the odds show nothing.
- **About half of those 18 lie where the odds hardly differ** (divergence under 0.05), so two tokens were nearly level.
- **It does not come from the length alone.** From 8,000 to 32,000 tokens, over the same scored tokens, the prompt rows change by -0.24 points (-0.95 to +0.51) and their odds by +0.12.
- **The forms of issue #177 are not shown to cause it.** Without them the prompt rows are 0.24 points under the replies at 32,000 tokens, and with them 0.42. The intervals overlap.
- **The mark was made for replies.** Both of Splash's routes give their rows by passes of 8. How far Splash's own prompt rows are from its replies is unknown: its tool gives one such row for each prompt it reads.

What remained was a difference too small for these texts to tell from chance. In the longer run it is 0.1 points of first choices, the mean of three arms. No fault was found, and a small one is not excluded.

## The longer run at 32,000 tokens

One text of four decided the figures there, and both margins were smaller than the error. **This rule was agreed with the reviewer and committed before the run.**

- **Texts.** 12 new ones after 32,000 tokens, half code and half prose, with 1,024 scored tokens each: 12,288 positions. All are replies of Splash: four sampled and four greedy ones, and earlier pieces of the four sessions of issue #49. They run in three batches of two and two, and only whole batches count. The four texts above stand beside them and enter no verdict. `code-rust` was the code of a prompt and no reply, unlike all others.
- **Arms.** The engine of commit `5dceb40c` with the forms of #182, without them, and with them and `state_rounded`. Each gives replies and prompt rows.
- **Intervals.** 10,000 draws with seed 1: first of the texts, then of runs of 64 positions in each, the same ones for the scores that are compared.

1. **The gate** is the protocol's: 98% of Splash's agreement with itself, on either count, over all positions. The margin gets a 95% interval. One count wholly over zero is a clear pass, both wholly under it a clear miss. Otherwise the arm is on the mark, and the plain figure decides.
2. **The forms of #182, and `state_rounded`,** are each compared with the arm without them: replies and prompt rows apart, by both counts, with intervals of 98.75% for the four tests. Harm is one of them wholly under zero. No harm is all four lower ends over -0.5 points. Anything else is open and gets a ticket.
3. **Harm, or a miss of the gate that the arm without the form does not share, keeps a form off past 2,051 tokens.** Open does not. A clear miss of the replies in every arm is a fault that goes before all other work. A clear miss of the prompt rows alone opens a ticket about the first token.
4. The figures without the first 256 tokens of each text come second and decide nothing.

**The result.** All three batches ended whole. Every arm is a clear pass:

| 12,288 positions, first choices / odds | Replies | Rows of the prompt pass |
| --- | ---: | ---: |
| *The mark* | 94.59% / 95.05% | the same |
| With the forms of #182 | 95.70% / 96.01% | 95.40% / 95.94% |
| Without them | 95.39% / 95.94% | 95.35% / 95.92% |
| With them and `state_rounded` | 95.39% / 95.92% | 95.47% / 95.97% |

The smallest lower end of a margin is +0.14 points on first choices and +0.52 on the odds.

| Difference, points (98.75%) | Replies, first choices | Replies, odds | Prompt rows, first choices | Prompt rows, odds | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Forms of #182 | +0.32 (-0.32 to +0.98) | +0.06 (-0.08 to +0.20) | +0.06 (-0.48 to +0.60) | +0.02 (-0.18 to +0.21) | No harm |
| `state_rounded` | -0.32 (-0.83 to +0.22) | -0.09 (-0.28 to +0.09) | +0.07 (-0.47 to +0.63) | +0.03 (-0.14 to +0.19) | Open |

- **The forms of #182 stay on** past 2,051 tokens.
- **`state_rounded` shows no harm, but the texts do not exclude a loss of 0.5 points in replies.** The first run had +0.38 points over both lengths. By the rule its fidelity does not hold it off.
- **Without the first 256 tokens** every margin is 1.7 points or more. This decides nothing.
- The highest footprint was 19.05 GB. [more.tsv](more.tsv) has every text.

`run.sh more-texts` cuts the texts, `run.sh more more-1` runs a batch, and `run.sh more-report` applies the rule ([more.py](more.py)).

## The joined engine, and `state_joined`

**This rule was agreed with the reviewer and committed before the run**, at `8bb740af`. The engine and the usual texts below changed after the reviewer had read it, also before the run. It was written for `state_joined` (issue #172), the recurrent state in two kernels, and `rounded_blocks` (issue #91), which chooses the blocks of a long prompt by near scores alone, as Splash does.

- **Texts.** The twelve of the longer run at 32,000 tokens, and the four of the first run at 8,000. Splash reads them again. Its agreement with itself is taken from those runs if its dumps are the same to the bit.
- **Engine.** The joined tree `283ae761`, which the report beside Splash (issue #95) measures: main at `a79cfe8e` (0.41.0-alpha) with the open pull requests of the engine. Its fidelity as a whole was never measured, so the gate of its default forms was a result of its own.
- **Arms.** The tree as it is, and with `state_joined`. Each gives replies and prompt rows. **`rounded_blocks` was taken out before the run**, because a form that keeps the exact choice may replace it. So points 2 and 3 use one pair, and point 4 has nothing to judge.
- **The usual texts too**, after their own prompts of 38 to 49 tokens, as replies in both arms. They run the kernels for short prompts (#196), which the long texts do not. Only the gate of [the protocol](../../qwen4-fidelity.md) judges them.
- **Not covered.** The output head computes every score here. In use it reads its second part only for tokens within reach (issue #97), and that choice is not tested by this run. Nor is the speculation loop.
- **The effect of a form** is its mean over replies and prompt rows, with the other form off and on. If the rounding of the arms is independent, the interval gets narrower than that of one pair, which left `state_rounded` open.
- **Intervals** as in the longer run: 10,000 draws with seed 1, of the texts and then of runs of 64 positions. Only whole batches count.

1. **The gate** is the one above, for every arm, route and length.
2. **Each form** gets its effect by both counts, with intervals of 97.5% for the two tests. Harm is one of them wholly under zero. No harm is both lower ends over -0.5 points. Anything else is open and gets a ticket.
3. **A loss in one route can hide in that mean.** So the effect in each route is harm too if an interval of 98.75% is wholly under zero, and "no harm" also needs all four of these effects over -0.5 points.
4. **The pair would ship, so it is judged too:** both forms against neither, by the four tests of the longer run. Harm there keeps the pair off past 2,051 tokens even if each form alone shows none, and only the better one goes on.
5. **Harm keeps a form off past 2,051 tokens**, and so does a miss of the gate with it, alone or with the other, where the default forms pass. Open does not.
6. **The twelve texts at 32,000 tokens decide 2 to 4.** The four at 8,000 are too few for that: there the gate decides, and the effects stand beside it.

The first choices that differ between an arm and the default forms are counted as well.

**The result.** Every part ended whole, and Splash gave the same dumps as before. Both arms pass at every length:

| First choices / odds | The mark | The tree as it is | With `state_joined` |
| --- | ---: | ---: | ---: |
| Usual texts, 4,096 positions | 94.51% / 95.07% | 95.70% / 96.16% | 95.56% / 96.24% |
| 8,000 tokens, replies, 4,096 positions | 95.25% / 95.36% | 95.53% / 95.98% | 95.68% / 96.02% |
| 8,000 tokens, prompt rows | the same | 96.14% / 96.11% | 95.63% / 96.15% |
| 32,000 tokens, replies, 12,288 positions | 94.59% / 95.05% | 95.50% / 95.95% | 95.32% / 95.90% |
| 32,000 tokens, prompt rows | the same | 95.48% / 95.92% | 95.51% / 95.95% |

- **At 32,000 tokens both arms are a clear pass** by both routes. The smallest lower end of a margin is +0.11 points on first choices and +0.50 on the odds. At 8,000 the plain figures pass and most intervals reach under the mark, as four texts allow no more.
- **`state_joined` does no harm by the rule, so it may be on.** Its effect at 32,000 tokens is -0.08 points of first choices (-0.46 to +0.32) and -0.01 of the odds (-0.11 to +0.10). The lower end is close to the limit: a loss of up to 0.46 points is not excluded.
- **At 8,000 tokens its effect is open**, which decides nothing by point 6: -0.18 points (-0.96 to +0.67) over both routes, and -0.51 (-1.51 to +0.54) in the prompt rows.
- It changes 521 of 12,288 first choices of the replies at 32,000 tokens and 482 of the prompt rows. At 8,000 it changes 171 and 144 of 4,096.
- The highest footprint was 18.99 GB. [forms.tsv](forms.tsv) has every figure of the long texts.

`run.sh forms more-1` runs a batch and `run.sh forms 8k` the shorter texts, with the results of the earlier runs in `FIRST`, a new folder in `OUT` and `FORMS="neither joined"`. The other arms name a form that main does not have. `run.sh forms-usual` runs the usual texts. `run.sh forms-report` applies the rule ([forms.py](forms.py)).

## `state_joined` after 8,000 tokens, and `router_rounded`

**This rule was committed before the run.** Nothing in this section is measured yet. It settles [issue #214](https://github.com/ddonofrio/lwie/issues/214) and the fidelity of [issue #240](https://github.com/ddonofrio/lwie/issues/240).

- **Texts.** The twelve of the longer run, cut after 8,000 tokens in place of 32,000, in the batches `mid-1` to `mid-3`: 12,288 positions. They score the same tokens as at 32,000. Splash reads them by both routes. `router_rounded` also runs over the twelve after 32,000 tokens, and over the usual texts.
- **Engine.** The commit that `conditions.txt` names, with its default forms. `state_joined` is one of them now, so the arm without it takes it out (`unjoined`). `router_rounded` is off, and its arm adds it (`router`).
- **Pairs.** `state_joined`: `neither`, the default forms, against `unjoined`, after 8,000 tokens. `router_rounded`: `router` against `neither`, after 8,000 and after 32,000 tokens, each length with a verdict of its own.
- **The verdict** is that of points 1, 2, 3 and 5 above, over the twelve texts of a length together. The usual texts have only the gate.
- **`state_joined`:** harm, or a miss of its own, turns it off at the lengths where it shows, from 2,052 tokens to under 32,000. No harm leaves it on. The issue closes with either. An open verdict also leaves it on, and the maintainer then decides about the issue.
- **`router_rounded`:** it goes on only if it passes every gate, shows no harm at both lengths, and whole prompts of 4,000 and 32,000 tokens gain on the [steady testbed](../../steady.md) in four processes of mirrored order. An open verdict leaves it off, because it would save about 0.2%.

`run.sh mid-texts` cuts the texts. For each batch, `run.sh splash mid-1` reads Splash and `FORMS="unjoined neither router" run.sh forms mid-1` runs the arms. `FORMS="neither router" run.sh forms more-1` does so after 32,000 tokens, with the results of the longer run in `FIRST`, and `FORMS="neither router" run.sh forms-usual` with the usual texts. `run.sh pair state_joined unjoined neither mid-1 mid-2 mid-3` gives a verdict. A batch needs 14 GB of free disk.

## Times and memory

Whole passes from the call to the result, medians, over one text of code. The first visits of [passes.tsv](passes.tsv) are in upward order.

| Tokens | 1 row, ms | 8 rows, ms | Missing experts at 8 rows | Expert slots | Footprint |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 12.5 and 13.0 | 21.9 and 21.9 | 3 to 4 | 9,344 | 18.75 GB |
| 8,000 | 12.8 and 12.9 | 23.2 and 23.7 | 2 to 3 | 9,280 | 18.74 GB |
| 32,000 | 13.1 and 13.2 | 25.1 and 24.8 | 4 | 9,120 | 18.74 GB |
| 97,000 | 13.6 and 14.0 | 30.6 and 29.3 | 13 to 17 | 8,704 | 18.76 GB |

- **At 32,000 tokens 8 rows cost 3 ms more** than at 1,000, with as many missing experts.
- #186 came into main after these runs. It takes 2% off passes of 8 rows past 32,000 tokens ([QWEN4-75](../../../.agents/investigations/qwen4-75.md)).
- **At 97,000 tokens more experts are missing**, because the store has 640 slots fewer and the text went on to other parts. The two causes were not told apart.
- **A change of the store takes 4.4 to 5.1 ms**, once each 4,096 tokens at most. A new text gave all slots back in 18 ms.
- **The highest footprint of all runs was 18.97 GB**, under the limit of 20.03. Swap did not grow while LWIE ran. It grew by 218 MB while Splash's `teacher-logits` read the texts.

All nine device tests of the prompt and of long texts passed on this tree before the measurements.

## Not measured

A context past 99,304 tokens, passes beside Splash in one session, and fidelity past 33,000 tokens.

## How to repeat

[run.sh](run.sh) runs every part and names its variables. [texts.py](texts.py) cuts the texts, and [score.py](score.py) scores a dump of 4 GB at a time, so that one LWIE dump lies on the disk. Splash was at `4250b866`. Its `teacher-logits` does not print the expert slots, neither here nor in [the reference](../qwen4-splash-baseline/reference.md). Parts `fidelity`, `chunks` and `more` name arms that main does not have before #182. A batch of `more` needs 14 GB of free disk.
