# LWIE and Splash on Qwen4-35B-A3B

[Method](../../qwen4-comparison.md) · [All tables](README.md) · [Every reply](visits.tsv)

**What was measured.** LWIE 0.59.3-beta, commit [`49b680a86861cdd20a98cfbd6f7a500315b8183f`](https://github.com/ddonofrio/lwie/tree/49b680a86861cdd20a98cfbd6f7a500315b8183f) of `main` with its default settings, and Splash 1.9.1 at `4250b866`, both with Qwen4-35B-A3B UD-IQ4_XS, one request at a time, on a Mac mini with M5 Pro and 24 GB, on 30 December 2026. LWIE guesses with incoai's DFlash2 draft and Splash with the draft of its own launch. [The steady testbed](../../steady.md) watched the clock, with the fan at its maximum. This is one of the two series of the beta. [The other](../omnicoder-m5-pro-v5/report.md) measures Qwen3.5 beside llama.cpp at the same commit.

**What changed since.** The LWIE of the [comparison with oMLX](../omnicoder-omlx-m5-pro/report.md) is 0.59.18-beta, commit [`fb37050a8a72e28e221bddad1d372e86da663d0d`](https://github.com/ddonofrio/lwie/tree/fb37050a8a72e28e221bddad1d372e86da663d0d). Between `49b680a8` and that commit the code of the Qwen4 module changed in one rule: an idle model now keeps its memory resident until it unloads, and before it let go ten minutes after the last request. The longest process of LWIE in this series lasted under six minutes, so the rule could not act in it, and its values stand for both commits.

**Speed.** LWIE is ahead at every point: tokens a second, first token and whole request, on short prompts, on rewritten texts, on new texts of 64 to 129,000 tokens and on second turns.

**Replies behind each point.** Each engine made 8 in four processes, in mirrored order.

**Memory.** The project accepts up to 1 GB more than the other engine for the speed. The peak of LWIE's process is 0.69 to 0.83 GB above that of Splash on short prompts, 0.37 at 4,000 tokens, 0.65 at 32,000 and 0.31 at 100,000, and 0.09 GB below it at 129,000. The report also reads the wired memory of the whole Mac. There the difference is 0.61 to 1.42 GB, which is above 1 GB on short prompts, on rewritten texts and at 4,000 and 32,000 tokens. It was 0.71 to 1.58 GB in [the series before](../qwen4-beside-splash/report.md). Swap grew in 3 of LWIE's 14 processes, by at most 10.2 MiB over the state before the start. The record does not tell the load from the requests.

**Refused processes.** The testbed refused the first process of Splash in `depth` twice in the morning, because the GPU reached 100 °C with the prompt of 129,000 tokens. The third one ran about six hours later, after the other stages and the Qwen3.5 series, and passed at 96 °C under the same limit and settings. The refused processes had read the spare new texts of that length. The last process of Splash, `depth-splash-4`, therefore stopped for lack of a text and none of its visits counts. The tools made further texts by the same method, and the process ran again from its start.

**Fidelity.** This commit passes [the fidelity protocol](../../qwen4-fidelity.md) through the passes of 16 replies of the served loop: 95.65% to 95.92% of first choices equal those of the reference, and 95.61% in the prompt pass. Splash agrees with itself on 96.44% of them. After 32,000 tokens it passes too, over [12 replies](../qwen4-long-context/README.md#the-longer-run-at-32000-tokens): 95.40% of first choices in the replies and 95.32% in the rows of the prompt, against a mark of 94.59% ([figures](fidelity-32k.tsv)).

## Generation

**Short prompts, temperature 1.0, top-p 0.95, top-k 20** · [CSV](charts/generation-short-sampled.csv) · [SVG](charts/generation-short-sampled.svg)

![Generation. Short prompts, temperature 1.0, top-p 0.95, top-k 20](charts/generation-short-sampled.png)

**Short prompts, temperature 0** · [CSV](charts/generation-short-greedy.csv) · [SVG](charts/generation-short-greedy.svg)

![Generation. Short prompts, temperature 0](charts/generation-short-greedy.png)

**Prompts of 64 to 1,024 tokens, temperature 0** · [CSV](charts/generation-length-short.csv) · [SVG](charts/generation-length-short.svg)

![Generation. Prompts of 64 to 1,024 tokens, temperature 0](charts/generation-length-short.png)

**Prompts of 4,000 to 129,000 tokens, temperature 0** · [CSV](charts/generation-length-long.csv) · [SVG](charts/generation-length-long.svg)

![Generation. Prompts of 4,000 to 129,000 tokens, temperature 0](charts/generation-length-long.png)

**Rewriting a given text with a small change, temperature 1.0, top-p 0.95, top-k 20** · [CSV](charts/generation-edit-sampled.csv) · [SVG](charts/generation-edit-sampled.svg)

![Generation. Rewriting a given text with a small change, temperature 1.0, top-p 0.95, top-k 20](charts/generation-edit-sampled.png)

**Rewriting a given text with a small change, temperature 0** · [CSV](charts/generation-edit-greedy.csv) · [SVG](charts/generation-edit-greedy.svg)

![Generation. Rewriting a given text with a small change, temperature 0](charts/generation-edit-greedy.png)

## First token

**Short prompts, temperature 1.0, top-p 0.95, top-k 20** · [CSV](charts/first-token-short-sampled.csv) · [SVG](charts/first-token-short-sampled.svg)

![First token. Short prompts, temperature 1.0, top-p 0.95, top-k 20](charts/first-token-short-sampled.png)

**Short prompts, temperature 0** · [CSV](charts/first-token-short-greedy.csv) · [SVG](charts/first-token-short-greedy.svg)

![First token. Short prompts, temperature 0](charts/first-token-short-greedy.png)

**Prompts of 64 to 1,024 tokens, temperature 0** · [CSV](charts/first-token-length-short.csv) · [SVG](charts/first-token-length-short.svg)

![First token. Prompts of 64 to 1,024 tokens, temperature 0](charts/first-token-length-short.png)

**Prompts of 4,000 to 129,000 tokens, temperature 0** · [CSV](charts/first-token-length-long.csv) · [SVG](charts/first-token-length-long.svg)

![First token. Prompts of 4,000 to 129,000 tokens, temperature 0](charts/first-token-length-long.png)

**Rewriting a given text with a small change, temperature 1.0, top-p 0.95, top-k 20** · [CSV](charts/first-token-edit-sampled.csv) · [SVG](charts/first-token-edit-sampled.svg)

![First token. Rewriting a given text with a small change, temperature 1.0, top-p 0.95, top-k 20](charts/first-token-edit-sampled.png)

**Rewriting a given text with a small change, temperature 0** · [CSV](charts/first-token-edit-greedy.csv) · [SVG](charts/first-token-edit-greedy.svg)

![First token. Rewriting a given text with a small change, temperature 0](charts/first-token-edit-greedy.png)

**Second turn of a conversation, temperature 0** · [CSV](charts/first-token-second-turn.csv) · [SVG](charts/first-token-second-turn.svg)

![First token. Second turn of a conversation, temperature 0](charts/first-token-second-turn.png)

## Whole request

A request on a new text is timed for 1,024 tokens in both engines. If its reply ended before, its time is computed: the first token, and the rest at the measured rate. An asterisk marks a point with such replies.

**Short prompts, temperature 1.0, top-p 0.95, top-k 20** · [CSV](charts/request-short-sampled.csv) · [SVG](charts/request-short-sampled.svg)

![Whole request. Short prompts, temperature 1.0, top-p 0.95, top-k 20](charts/request-short-sampled.png)

**Short prompts, temperature 0** · [CSV](charts/request-short-greedy.csv) · [SVG](charts/request-short-greedy.svg)

![Whole request. Short prompts, temperature 0](charts/request-short-greedy.png)

**Prompts of 64 to 1,024 tokens, temperature 0** · [CSV](charts/request-length-short.csv) · [SVG](charts/request-length-short.svg)

![Whole request. Prompts of 64 to 1,024 tokens, temperature 0](charts/request-length-short.png)

**Prompts of 4,000 to 129,000 tokens, temperature 0** · [CSV](charts/request-length-long.csv) · [SVG](charts/request-length-long.svg)

![Whole request. Prompts of 4,000 to 129,000 tokens, temperature 0](charts/request-length-long.png)

**Rewriting a given text with a small change, temperature 1.0, top-p 0.95, top-k 20** · [CSV](charts/request-edit-sampled.csv) · [SVG](charts/request-edit-sampled.svg)

![Whole request. Rewriting a given text with a small change, temperature 1.0, top-p 0.95, top-k 20](charts/request-edit-sampled.png)

**Rewriting a given text with a small change, temperature 0** · [CSV](charts/request-edit-greedy.csv) · [SVG](charts/request-edit-greedy.svg)

![Whole request. Rewriting a given text with a small change, temperature 0](charts/request-edit-greedy.png)

## Memory

**Short prompts, temperature 1.0, top-p 0.95, top-k 20, memory of the process** · [CSV](charts/memory-short-sampled.csv) · [SVG](charts/memory-short-sampled.svg)

![Memory. Short prompts, temperature 1.0, top-p 0.95, top-k 20, memory of the process](charts/memory-short-sampled.png)

**Prompts of 4,000 to 129,000 tokens, temperature 0, memory of the process** · [CSV](charts/memory-length-long.csv) · [SVG](charts/memory-length-long.svg)

![Memory. Prompts of 4,000 to 129,000 tokens, temperature 0, memory of the process](charts/memory-length-long.png)

**Short prompts, temperature 1.0, top-p 0.95, top-k 20, wired memory of the Mac** · [CSV](charts/wired-short-sampled.csv) · [SVG](charts/wired-short-sampled.svg)

![Memory. Short prompts, temperature 1.0, top-p 0.95, top-k 20, wired memory of the Mac](charts/wired-short-sampled.png)

**Prompts of 4,000 to 129,000 tokens, temperature 0, wired memory of the Mac** · [CSV](charts/wired-length-long.csv) · [SVG](charts/wired-length-long.svg)

![Memory. Prompts of 4,000 to 129,000 tokens, temperature 0, wired memory of the Mac](charts/wired-length-long.png)

## New and repeated text after long prompts

At temperature 0 a reply can repeat itself or its prompt, and a draft guesses such text almost whole. A reply is new text if under half of its runs of 12 words came before. This rule was fixed before the series. It sorts each engine's replies by their own text, so the two columns need not hold the same prompts. A cell has the median, the lowest and the highest median of a process, and the replies.

| Tokens of the prompt | Replies counted | Splash 1.9.1, tokens/s | LWIE, tokens/s | Standing |
| ---: | --- | --- | --- | --- |
| 4,000 | every reply | 127.9 (118.8 to 132.2), 8 | 187.2 (163.4 to 220.6), 8 | LWIE ahead |
| 4,000 | new text | 127.9 (118.8 to 132.2), 8 | 183.8 (163.4 to 199.5), 7 | LWIE ahead |
| 32,000 | every reply | 111.8 (109.3 to 123.6), 8 | 152.5 (147.4 to 158.1), 8 | LWIE ahead |
| 32,000 | new text | 111.8 (109.3 to 123.6), 8 | 152.5 (147.4 to 158.1), 8 | LWIE ahead |
| 100,000 | every reply | 107.6 (103.8 to 110.4), 8 | 141.2 (130.9 to 150.2), 8 | LWIE ahead |
| 100,000 | new text | 107.6 (103.8 to 110.4), 8 | 141.2 (130.9 to 150.2), 8 | LWIE ahead |
| 129,000 | every reply | 111.8 (98.9 to 116.6), 8 | 146.2 (144.3 to 179.9), 8 | LWIE ahead |
| 129,000 | new text | 111.8 (98.9 to 116.6), 8 | 146.2 (144.3 to 179.9), 8 | LWIE ahead |

## Cycles, experts and slots

The service names no cycles to its HTTP clients. So after the timed series one more process of the same build for each stage made LWIE's requests again through the control socket, in the order of a timed process. That gives the engine's own counts, and nothing in it was timed. **These are other replies than the timed ones**, and L and E draw other texts. So LWIE's time per cycle is rough: the tokens of a cycle of these replies divided by the rate of the timed ones. Splash's cycles and rate come from the same visits. The slots are those after the reply.

| Request | LWIE, tokens a cycle | Splash, tokens a cycle | LWIE, ms a cycle | Splash, ms a cycle | LWIE, experts read a token | LWIE, expert slots | LWIE's counted replies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D `code-32k` | 2.90 | 2.83 | 19.0 | 25.3 | 0.58 | 9,344 | 2 |
| G `code` | 3.07 | 2.79 | 18.8 | 23.6 | 0.43 | 9,404 | 2 |
| D `code-64` | 3.06 | 2.87 | 18.6 | 23.6 | 0.22 | 9,404 | 2 |
| D `code-256` | 3.91 | 3.01 | 19.7 | 24.8 | 0.35 | 9,404 | 2 |
| D `code-1k` | 3.44 | 3.05 | 17.4 | 25.1 | 0.24 | 9,404 | 2 |
| D `code-4k` | 3.55 | 3.28 | 19.0 | 25.7 | 0.46 | 9,376 | 2 |
| D `code-100k` | 2.69 | 2.73 | 19.0 | 25.4 | 0.72 | 8,992 | 1 |
| D `code-129k` | 2.90 | 2.90 | 19.8 | 25.9 | 0.76 | 8,800 | 1 |
| G `prose-new` | 2.94 | 2.58 | 20.2 | 22.3 | 0.41 | 9,440 | 2 |
| L `code` | 2.87 | 2.38 | 17.8 | 21.8 | 0.50 | 9,440 | 2 |
| G `prose` | 2.45 | 2.35 | 18.0 | 21.6 | 0.30 | 9,440 | 2 |
| L `code-new` | 3.93 | 2.75 | 21.6 | 24.3 | 0.43 | 9,440 | 2 |
| L `prose` | 2.22 | 2.06 | 16.2 | 20.2 | 0.26 | 9,440 | 2 |
| G `code` | 3.13 | 2.85 | 19.2 | 23.3 | 0.47 | 9,440 | 2 |
| L `prose-new` | 2.49 | 2.17 | 16.8 | 20.8 | 0.17 | 9,440 | 2 |
| G `code-new` | 3.65 | 3.28 | 19.0 | 26.2 | 0.55 | 9,440 | 2 |
| E `edit-prose` | 9.56 | 7.17 | 22.7 | 32.9 | 0.19 | 9,376 | 2 |
| E `edit` | 13.43 | 7.65 | 30.3 | 38.8 | 0.83 | 9,376 | 2 |
| E `edit-long` | 13.20 | 7.63 | 27.9 | 39.2 | 0.32 | 9,376 | 2 |
| EG `edit` | 13.42 | 7.65 | 28.7 | 38.0 | 0.37 | 9,376 | 2 |
| EG `edit-long` | 13.46 | 7.75 | 28.6 | 39.2 | 0.24 | 9,376 | 2 |
| EG `edit-prose` | 10.24 | 7.36 | 24.3 | 32.9 | 0.22 | 9,376 | 2 |

## Fidelity

| Route | Positions | Same first choice | Shared odds | Against the mark |
| --- | --- | --- | --- | --- |
| replay 1 | 4096 | 95.92% | 96.18% | passes |
| replay 2 | 4096 | 95.65% | 96.34% | passes |
| replay 3 | 4096 | 95.73% | 96.11% | passes |
| replay 4 | 4096 | 95.68% | 96.16% | passes |
| plain steps | 4096 | 95.95% | 96.30% | passes |
| prompt pass | 4096 | 95.61% | 96.11% | passes |

The mark is 94.51% of first choices or 95.07% of shared odds, 98% of Splash's agreement with itself. Plain steps are shown for comparison and decide nothing.

The passes of the replays come from the loop's own program at the same commit, because the service does not list them. It holds the draft's tables in memory, so its expert store is a little smaller. Its passes have 5.20 rows in the mean, and the service's 4.99 on the same prompts (L).

**Code and prose apart.** The mark holds for all positions together, and neither kind has one of its own. Agreement on prose is lower than on code for Splash with itself too, so read each beside that line:

| Route | code, first choice | code, shared odds | prose, first choice | prose, shared odds |
| --- | --- | --- | --- | --- |
| Splash with itself | 98.29% | 98.58% | 94.58% | 95.44% |
| replay 1 | 97.46% | 97.99% | 94.38% | 94.36% |
| replay 2 | 97.36% | 98.08% | 93.95% | 94.60% |
| replay 3 | 97.41% | 97.97% | 94.04% | 94.26% |
| replay 4 | 97.51% | 98.02% | 93.85% | 94.30% |
| plain steps | 97.46% | 98.10% | 94.43% | 94.49% |
| prompt pass | 97.66% | 97.99% | 93.55% | 94.24% |

Share of the positions that passes of each number of rows scored:

| Route | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 13 | 15 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| replay 1 | 0.4% | 1.7% | 6.4% | 27.4% | 1.0% | 24.2% | 22.5% | 11.5% | 0.0% | 0.0% | 0.0% | 4.9% |
| replay 2 | 0.6% | 1.8% | 6.2% | 25.9% | 1.5% | 30.5% | 23.2% | 10.4% | 0.0% | 0.0% | 0.0% | 0.0% |
| replay 3 | 0.5% | 2.4% | 6.4% | 33.3% | 1.7% | 29.0% | 17.9% | 8.6% | 0.2% | 0.0% | 0.1% | 0.0% |
| replay 4 | 0.4% | 1.5% | 5.9% | 28.6% | 1.2% | 26.7% | 23.5% | 11.7% | 0.0% | 0.2% | 0.0% | 0.2% |
| plain steps | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## Where Splash is ahead

| Figure | Request | Splash | Splash 1.9.1 | LWIE | LWIE against Splash | Standing | Processes | Replies |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| Memory of the process, GB | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 18.06 (18.03 to 18.10) | 18.82 (18.82 to 18.82) | +0.76 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 18.13 (18.08 to 18.13) | 18.82 (18.82 to 18.82) | +0.69 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 18.07 (17.97 to 18.16) | 18.82 (18.82 to 18.83) | +0.75 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 18.03 (17.96 to 18.06) | 18.83 (18.82 to 18.83) | +0.79 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-4k`, temperature 0 | as launched | 18.49 (18.41 to 18.50) | 18.86 (18.86 to 18.86) | +0.37 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-32k`, temperature 0 | as launched | 18.47 (18.44 to 18.49) | 19.12 (19.12 to 19.12) | +0.65 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-100k`, temperature 0 | as launched | 18.94 (18.92 to 19.00) | 19.25 (19.25 to 19.25) | +0.31 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.01 (16.99 to 17.18) | 18.39 (18.37 to 18.55) | +1.38 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.13 (16.91 to 17.16) | 18.44 (18.37 to 18.59) | +1.32 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.10 (16.74 to 17.23) | 18.39 (18.37 to 18.55) | +1.29 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.19 (17.16 to 17.24) | 18.48 (18.18 to 18.55) | +1.29 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-4k`, temperature 0 | as launched | 17.54 (17.52 to 17.56) | 18.55 (18.42 to 18.61) | +1.00 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-32k`, temperature 0 | as launched | 17.57 (17.57 to 17.63) | 18.80 (18.66 to 18.90) | +1.23 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-100k`, temperature 0 | as launched | 18.06 (18.05 to 18.10) | 18.94 (18.85 to 19.11) | +0.88 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-129k`, temperature 0 | as launched | 18.43 (18.31 to 18.45) | 19.04 (18.90 to 19.09) | +0.61 GB | Splash ahead | 4 | 8 |

## Side by side

The median of the replies, and in parentheses the lowest and the highest median of a process. Level: these ranges overlap. The 95% intervals in [all tables](README.md) are the stricter reading, so a point can be level here and have a difference there.

| Figure | Request | Splash | Splash 1.9.1 | LWIE | LWIE against Splash | Standing | Processes | Replies |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| Generation, tokens/s | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 109.2 (106.7 to 109.2) | 161.1 (154.9 to 168.5) | +47.5% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 113.2 (111.1 to 125.6) | 182.1 (168.8 to 226.1) | +60.8% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 102.3 (101.0 to 104.6) | 136.9 (134.0 to 140.8) | +33.8% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 104.4 (103.3 to 106.7) | 148.1 (142.8 to 151.9) | +41.9% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code`, temperature 0 | as launched | 122.2 (117.7 to 128.4) | 162.9 (159.8 to 164.8) | +33.2% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-new`, temperature 0 | as launched | 124.8 (115.2 to 129.7) | 192.6 (192.5 to 193.2) | +54.3% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `prose`, temperature 0 | as launched | 109.1 (107.8 to 110.6) | 135.9 (133.4 to 138.9) | +24.6% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `prose-new`, temperature 0 | as launched | 115.7 (113.2 to 118.0) | 145.9 (143.1 to 150.9) | +26.1% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-64`, temperature 0 | as launched | 121.7 (120.1 to 122.7) | 164.5 (158.6 to 174.6) | +35.2% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-256`, temperature 0 | as launched | 121.3 (114.9 to 126.9) | 198.6 (192.8 to 212.5) | +63.7% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-1k`, temperature 0 | as launched | 121.6 (118.2 to 127.8) | 197.6 (182.2 to 206.3) | +62.5% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-4k`, temperature 0 | as launched | 127.9 (118.8 to 132.2) | 187.2 (163.4 to 220.6) | +46.4% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-32k`, temperature 0 | as launched | 111.8 (109.3 to 123.6) | 152.5 (147.4 to 158.1) | +36.4% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-100k`, temperature 0 | as launched | 107.6 (103.8 to 110.4) | 141.2 (130.9 to 150.2) | +31.3% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-129k`, temperature 0 | as launched | 111.8 (98.9 to 116.6) | 146.2 (144.3 to 179.9) | +30.7% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `edit`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 197.0 (195.6 to 198.8) | 443.7 (441.0 to 451.1) | +125.3% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `edit-long`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 194.6 (190.4 to 195.0) | 473.8 (469.0 to 474.7) | +143.4% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `edit-prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 217.5 (215.0 to 219.0) | 420.1 (420.1 to 423.9) | +93.1% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `edit`, temperature 0 | as launched | 201.4 (200.9 to 202.5) | 468.2 (467.1 to 470.9) | +132.4% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `edit-long`, temperature 0 | as launched | 197.9 (195.8 to 198.7) | 470.5 (466.2 to 472.3) | +137.8% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `edit-prose`, temperature 0 | as launched | 223.4 (218.0 to 226.1) | 421.4 (419.7 to 422.1) | +88.6% | LWIE ahead | 4 | 8 |
| First token, s | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.50 (0.46 to 0.59) | 0.09 (0.09 to 0.10) | -81.4% | LWIE ahead | 4 | 8 |
| First token, s | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.52 (0.51 to 0.55) | 0.08 (0.08 to 0.10) | -83.8% | LWIE ahead | 4 | 8 |
| First token, s | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.33 (0.32 to 0.38) | 0.08 (0.08 to 0.09) | -74.1% | LWIE ahead | 4 | 8 |
| First token, s | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.51 (0.49 to 0.53) | 0.08 (0.08 to 0.08) | -84.4% | LWIE ahead | 4 | 8 |
| First token, s | `code`, temperature 0 | as launched | 0.55 (0.53 to 0.59) | 0.09 (0.09 to 0.09) | -83.6% | LWIE ahead | 4 | 8 |
| First token, s | `code-new`, temperature 0 | as launched | 0.49 (0.48 to 0.50) | 0.08 (0.08 to 0.08) | -83.1% | LWIE ahead | 4 | 8 |
| First token, s | `prose`, temperature 0 | as launched | 0.53 (0.49 to 0.58) | 0.09 (0.09 to 0.10) | -83.6% | LWIE ahead | 4 | 8 |
| First token, s | `prose-new`, temperature 0 | as launched | 0.56 (0.54 to 0.57) | 0.09 (0.09 to 0.09) | -83.9% | LWIE ahead | 4 | 8 |
| First token, s | `code-64`, temperature 0 | as launched | 0.58 (0.55 to 0.60) | 0.09 (0.09 to 0.09) | -84.7% | LWIE ahead | 4 | 8 |
| First token, s | `code-256`, temperature 0 | as launched | 0.71 (0.70 to 0.72) | 0.16 (0.15 to 0.16) | -77.8% | LWIE ahead | 4 | 8 |
| First token, s | `code-1k`, temperature 0 | as launched | 0.96 (0.92 to 1.00) | 0.40 (0.39 to 0.40) | -58.9% | LWIE ahead | 4 | 8 |
| First token, s | `code-4k`, temperature 0 | as launched | 1.50 (1.42 to 1.55) | 1.35 (1.34 to 1.35) | -10.1% | LWIE ahead | 4 | 8 |
| First token, s | `code-32k`, temperature 0 | as launched | 11.89 (11.83 to 11.92) | 10.77 (10.75 to 10.80) | -9.4% | LWIE ahead | 4 | 8 |
| First token, s | `code-100k`, temperature 0 | as launched | 37.09 (36.97 to 37.20) | 34.83 (34.76 to 34.93) | -6.1% | LWIE ahead | 4 | 8 |
| First token, s | `code-129k`, temperature 0 | as launched | 48.28 (47.87 to 48.76) | 45.44 (45.28 to 45.72) | -5.9% | LWIE ahead | 4 | 8 |
| First token, s | `edit`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.90 (0.90 to 0.91) | 0.31 (0.31 to 0.31) | -66.0% | LWIE ahead | 4 | 8 |
| First token, s | `edit-long`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 1.01 (1.00 to 1.01) | 0.42 (0.42 to 0.42) | -58.5% | LWIE ahead | 4 | 8 |
| First token, s | `edit-prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.82 (0.79 to 0.82) | 0.22 (0.22 to 0.22) | -73.5% | LWIE ahead | 4 | 8 |
| First token, s | `edit`, temperature 0 | as launched | 0.88 (0.87 to 0.88) | 0.28 (0.28 to 0.28) | -68.2% | LWIE ahead | 4 | 8 |
| First token, s | `edit-long`, temperature 0 | as launched | 0.97 (0.96 to 0.97) | 0.41 (0.41 to 0.41) | -57.6% | LWIE ahead | 4 | 8 |
| First token, s | `edit-prose`, temperature 0 | as launched | 0.79 (0.78 to 0.81) | 0.22 (0.22 to 0.22) | -72.7% | LWIE ahead | 4 | 8 |
| First token, s | `code-4k`, second turn, temperature 0 | as launched | 0.23 (0.23 to 0.45) | 0.08 (0.07 to 0.08) | -66.7% | LWIE ahead | 4 | 8 |
| First token, s | `code-32k`, second turn, temperature 0 | as launched | 0.25 (0.21 to 0.51) | 0.08 (0.08 to 0.08) | -68.9% | LWIE ahead | 4 | 8 |
| Whole request, s | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 9.96 (9.95 to 10.10) | 6.44 (6.17 to 6.73) | -35.3% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 9.56 (8.89 to 9.73) | 5.71 (4.78 to 6.15) | -40.3% | LWIE ahead | 4 | 8 |
| Whole request, s | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 10.37 (10.14 to 10.51) | 7.56 (7.35 to 7.72) | -27.1% | LWIE ahead | 4 | 8 |
| Whole request, s | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 10.29 (10.14 to 10.41) | 6.99 (6.81 to 7.25) | -32.1% | LWIE ahead | 4 | 8 |
| Whole request, s | `code`, temperature 0 | as launched | 8.90 (8.50 to 9.26) | 6.37 (6.30 to 6.50) | -28.5% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-new`, temperature 0 | as launched | 8.68 (8.43 to 9.38) | 5.39 (5.38 to 5.40) | -37.9% | LWIE ahead | 4 | 8 |
| Whole request, s | `prose`, temperature 0 | as launched | 9.91 (9.80 to 10.01) | 7.62 (7.46 to 7.75) | -23.1% | LWIE ahead | 4 | 8 |
| Whole request, s | `prose-new`, temperature 0 | as launched | 9.42 (9.24 to 9.57) | 7.10 (6.87 to 7.24) | -24.6% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-64`, temperature 0 | as launched | 9.01* (8.94 to 9.07) | 6.31* (5.95 to 6.55) | -30.0% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-256`, temperature 0 | as launched | 9.16 (8.81 to 9.61) | 5.30 (4.99 to 5.47) | -42.1% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-1k`, temperature 0 | as launched | 9.36 (8.96 to 9.65) | 5.59 (5.35 to 6.02) | -40.3% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-4k`, temperature 0 | as launched | 9.46 (9.16 to 10.11) | 6.82 (6.22 to 7.71) | -28.0% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-32k`, temperature 0 | as launched | 21.00 (20.30 to 21.28) | 17.50 (17.34 to 17.75) | -16.6% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-100k`, temperature 0 | as launched | 46.65 (46.47 to 46.93) | 42.14 (41.60 to 42.58) | -9.7% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-129k`, temperature 0 | as launched | 57.25 (56.89 to 59.13) | 52.56 (51.28 to 52.65) | -8.2% | LWIE ahead | 4 | 8 |
| Whole request, s | `edit`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 3.98 (3.95 to 4.00) | 1.68 (1.66 to 1.69) | -57.7% | LWIE ahead | 4 | 8 |
| Whole request, s | `edit-long`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 6.26 (6.25 to 6.39) | 2.58 (2.57 to 2.60) | -58.8% | LWIE ahead | 4 | 8 |
| Whole request, s | `edit-prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 2.78 (2.75 to 2.82) | 1.24 (1.23 to 1.24) | -55.4% | LWIE ahead | 4 | 8 |
| Whole request, s | `edit`, temperature 0 | as launched | 3.88 (3.85 to 3.88) | 1.57 (1.56 to 1.57) | -59.6% | LWIE ahead | 4 | 8 |
| Whole request, s | `edit-long`, temperature 0 | as launched | 6.14 (6.11 to 6.19) | 2.59 (2.58 to 2.60) | -57.9% | LWIE ahead | 4 | 8 |
| Whole request, s | `edit-prose`, temperature 0 | as launched | 2.73 (2.71 to 2.78) | 1.24 (1.23 to 1.24) | -54.7% | LWIE ahead | 4 | 8 |
| Memory of the process, GB | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 18.06 (18.03 to 18.10) | 18.82 (18.82 to 18.82) | +0.76 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 18.13 (18.08 to 18.13) | 18.82 (18.82 to 18.82) | +0.69 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 18.07 (17.97 to 18.16) | 18.82 (18.82 to 18.83) | +0.75 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 18.03 (17.96 to 18.06) | 18.83 (18.82 to 18.83) | +0.79 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-4k`, temperature 0 | as launched | 18.49 (18.41 to 18.50) | 18.86 (18.86 to 18.86) | +0.37 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-32k`, temperature 0 | as launched | 18.47 (18.44 to 18.49) | 19.12 (19.12 to 19.12) | +0.65 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-100k`, temperature 0 | as launched | 18.94 (18.92 to 19.00) | 19.25 (19.25 to 19.25) | +0.31 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-129k`, temperature 0 | as launched | 19.34 (19.34 to 19.35) | 19.24 (19.24 to 19.24) | -0.09 GB | LWIE ahead | 4 | 8 |
| Wired memory, GB | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.01 (16.99 to 17.18) | 18.39 (18.37 to 18.55) | +1.38 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.13 (16.91 to 17.16) | 18.44 (18.37 to 18.59) | +1.32 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.10 (16.74 to 17.23) | 18.39 (18.37 to 18.55) | +1.29 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.19 (17.16 to 17.24) | 18.48 (18.18 to 18.55) | +1.29 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-4k`, temperature 0 | as launched | 17.54 (17.52 to 17.56) | 18.55 (18.42 to 18.61) | +1.00 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-32k`, temperature 0 | as launched | 17.57 (17.57 to 17.63) | 18.80 (18.66 to 18.90) | +1.23 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-100k`, temperature 0 | as launched | 18.06 (18.05 to 18.10) | 18.94 (18.85 to 19.11) | +0.88 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-129k`, temperature 0 | as launched | 18.43 (18.31 to 18.45) | 19.04 (18.90 to 19.09) | +0.61 GB | Splash ahead | 4 | 8 |

## Swap

| Process | Engine | Before, MiB | Highest, MiB | After, MiB |
| --- | --- | ---: | ---: | ---: |
| depth-discarded-splash-1 | Splash | 893 | 893 | 893 |
| depth-discarded-splash-1~2 | Splash | 869 | 869 | 869 |
| main-discarded-splash-1 | Splash | 861 | 861 | 861 |
| main-splash-1 | Splash | 861 | 861 | 861 |
| main-lwie-1 | LWIE | 861 | 861 | 861 |
| main-lwie-2 | LWIE | 861 | 862 | 862 |
| main-splash-2 | Splash | 862 | 862 | 862 |
| main-splash-3 | Splash | 862 | 862 | 854 |
| main-lwie-3 | LWIE | 854 | 854 | 854 |
| main-lwie-4 | LWIE | 854 | 854 | 854 |
| main-splash-4 | Splash | 854 | 854 | 854 |
| repeat-splash-1 | Splash | 854 | 854 | 854 |
| repeat-lwie-1 | LWIE | 854 | 854 | 854 |
| repeat-lwie-2 | LWIE | 854 | 864 | 864 |
| repeat-splash-2 | Splash | 864 | 864 | 864 |
| repeat-splash-3 | Splash | 864 | 864 | 864 |
| repeat-lwie-3 | LWIE | 864 | 864 | 864 |
| repeat-lwie-4 | LWIE | 864 | 864 | 864 |
| repeat-splash-4 | Splash | 864 | 864 | 864 |
| depth-discarded-splash-1~3 | Splash | 750 | 750 | 750 |
| depth-splash-1~3 | Splash | 750 | 750 | 750 |
| depth-lwie-1 | LWIE | 750 | 750 | 750 |
| depth-discarded-lwie-1 | LWIE | 750 | 750 | 750 |
| depth-lwie-2 | LWIE | 750 | 758 | 750 |
| depth-splash-2 | Splash | 750 | 750 | 750 |
| depth-splash-3 | Splash | 750 | 750 | 750 |
| depth-lwie-3 | LWIE | 750 | 750 | 750 |
| depth-lwie-4 | LWIE | 750 | 750 | 750 |
| depth-discarded-lwie-1~2 | LWIE | 750 | 750 | 750 |
| depth-splash-4~2 | Splash | 750 | 750 | 750 |
