# LWIE and Splash on Qwen4-35B-A3B

[Method](../../qwen4-comparison.md) · [All tables](README.md) · [Every reply](visits.tsv)

**What was measured.** LWIE 0.58.1-alpha, commit [`b2469a754a26daabd43c5bb3aa6306a12029f484`](https://github.com/ddonofrio/lwie/tree/b2469a754a26daabd43c5bb3aa6306a12029f484) with its default settings, and Splash 1.9.1 at `4250b866`, both with Qwen4-35B-A3B UD-IQ4_XS, one request at a time, on a Mac mini with M5 Pro and 24 GB, on 28 December 2026. LWIE guesses with incoai's DFlash2 draft and Splash with the draft of its own launch. [The steady testbed](../../steady.md) watched the clock, with the fan at its maximum.

**The code.** Every figure is of commit `b2469a75`, which has the same files as `main` at [`8db3e809`](https://github.com/ddonofrio/lwie/tree/8db3e809c767b1adf7c0e154cfa79a65cb3ce1a5). Only the second turns are of `7fdbea4a8`, whose code is that of `main` at [`834964f1`](https://github.com/ddonofrio/lwie/tree/834964f18e8603a1e7fc1b2a5b370a2e8ca56f46). This later commit only changes which tokens of a prompt LWIE reuses, so the other points should not move. That is a reading of the code and not a measurement.

**Replies behind each point.** Each engine made them in four processes, in mirrored order: 8 up to 4,000 tokens, on the short prompts and on the rewritten texts, and 4 at 32,000, 100,000 and 129,000. The second turn has 8 at 4,000 tokens and 4 at 32,000.

**Memory.** LWIE's peak is 0.81 to 0.96 GB above Splash's on short prompts, 0.90 at 4,000 tokens, 0.99 at 32,000 and 0.39 at 100,000, and 0.06 GB below it at 129,000.

**Fidelity was not measured again.** [The series before](../qwen4-m5-pro/README.md) scored commit `0e2ab156`, which passed. By the code, what was turned on since then keeps the bits of the target model.

## Generation

**Short prompts, temperature 1.0, top-p 0.95, top-k 20** · [CSV](charts/generation-short-sampled.csv) · [SVG](charts/generation-short-sampled.svg)

![Generation. Short prompts, temperature 1.0, top-p 0.95, top-k 20](charts/generation-short-sampled.png)

**Short prompts, temperature 0** · [CSV](charts/generation-short-greedy.csv) · [SVG](charts/generation-short-greedy.svg)

![Generation. Short prompts, temperature 0](charts/generation-short-greedy.png)

**Prompts of 64 to 1,024 tokens, temperature 0** · [CSV](charts/generation-length-short.csv) · [SVG](charts/generation-length-short.svg)

![Generation. Prompts of 64 to 1,024 tokens, temperature 0](charts/generation-length-short.png)

**Prompts of 4,000 to 129,000 tokens, temperature 0** · [CSV](charts/generation-length-long.csv) · [SVG](charts/generation-length-long.svg)

![Generation. Prompts of 4,000 to 129,000 tokens, temperature 0](charts/generation-length-long.png)

**Text written again with a change, temperature 1.0, top-p 0.95, top-k 20** · [CSV](charts/generation-edit-sampled.csv) · [SVG](charts/generation-edit-sampled.svg)

![Generation. Text written again with a change, temperature 1.0, top-p 0.95, top-k 20](charts/generation-edit-sampled.png)

**Text written again with a change, temperature 0** · [CSV](charts/generation-edit-greedy.csv) · [SVG](charts/generation-edit-greedy.svg)

![Generation. Text written again with a change, temperature 0](charts/generation-edit-greedy.png)

## First token

**Short prompts, temperature 1.0, top-p 0.95, top-k 20** · [CSV](charts/first-token-short-sampled.csv) · [SVG](charts/first-token-short-sampled.svg)

![First token. Short prompts, temperature 1.0, top-p 0.95, top-k 20](charts/first-token-short-sampled.png)

**Short prompts, temperature 0** · [CSV](charts/first-token-short-greedy.csv) · [SVG](charts/first-token-short-greedy.svg)

![First token. Short prompts, temperature 0](charts/first-token-short-greedy.png)

**Prompts of 64 to 1,024 tokens, temperature 0** · [CSV](charts/first-token-length-short.csv) · [SVG](charts/first-token-length-short.svg)

![First token. Prompts of 64 to 1,024 tokens, temperature 0](charts/first-token-length-short.png)

**Prompts of 4,000 to 129,000 tokens, temperature 0** · [CSV](charts/first-token-length-long.csv) · [SVG](charts/first-token-length-long.svg)

![First token. Prompts of 4,000 to 129,000 tokens, temperature 0](charts/first-token-length-long.png)

**Text written again with a change, temperature 1.0, top-p 0.95, top-k 20** · [CSV](charts/first-token-edit-sampled.csv) · [SVG](charts/first-token-edit-sampled.svg)

![First token. Text written again with a change, temperature 1.0, top-p 0.95, top-k 20](charts/first-token-edit-sampled.png)

**Text written again with a change, temperature 0** · [CSV](charts/first-token-edit-greedy.csv) · [SVG](charts/first-token-edit-greedy.svg)

![First token. Text written again with a change, temperature 0](charts/first-token-edit-greedy.png)

**Second turn of a conversation, temperature 0** · [CSV](charts/first-token-second-turn.csv) · [SVG](charts/first-token-second-turn.svg)

![First token. Second turn of a conversation, temperature 0](charts/first-token-second-turn.png)

**The second turns come from a run of their own**, with both engines, on LWIE 0.58.2-alpha, `main` at [`834964f1`](https://github.com/ddonofrio/lwie/commit/834964f18e8603a1e7fc1b2a5b370a2e8ca56f46). They were repeated because one of LWIE's twelve in the series was slow (0.49 s): its reply came back as text, split into other tokens than the model wrote, and LWIE read it again. That commit repairs this. Splash had two slow ones in the series (0.68 and 0.81 s) and none in the repeat. In the repeat one of LWIE's twelve was still slow (0.49 s): its reply ended in spaces, which the chat template removes, so the text was no longer the same. The second turns of the series stay in [all tables](README.md).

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

**Text written again with a change, temperature 1.0, top-p 0.95, top-k 20** · [CSV](charts/request-edit-sampled.csv) · [SVG](charts/request-edit-sampled.svg)

![Whole request. Text written again with a change, temperature 1.0, top-p 0.95, top-k 20](charts/request-edit-sampled.png)

**Text written again with a change, temperature 0** · [CSV](charts/request-edit-greedy.csv) · [SVG](charts/request-edit-greedy.svg)

![Whole request. Text written again with a change, temperature 0](charts/request-edit-greedy.png)

## Memory

**Short prompts, temperature 1.0, top-p 0.95, top-k 20, memory of the process** · [CSV](charts/memory-short-sampled.csv) · [SVG](charts/memory-short-sampled.svg)

![Memory. Short prompts, temperature 1.0, top-p 0.95, top-k 20, memory of the process](charts/memory-short-sampled.png)

**Prompts of 4,000 to 129,000 tokens, temperature 0, memory of the process** · [CSV](charts/memory-length-long.csv) · [SVG](charts/memory-length-long.svg)

![Memory. Prompts of 4,000 to 129,000 tokens, temperature 0, memory of the process](charts/memory-length-long.png)

**Short prompts, temperature 1.0, top-p 0.95, top-k 20, wired memory of the Mac** · [CSV](charts/wired-short-sampled.csv) · [SVG](charts/wired-short-sampled.svg)

![Memory. Short prompts, temperature 1.0, top-p 0.95, top-k 20, wired memory of the Mac](charts/wired-short-sampled.png)

**Prompts of 4,000 to 129,000 tokens, temperature 0, wired memory of the Mac** · [CSV](charts/wired-length-long.csv) · [SVG](charts/wired-length-long.svg)

![Memory. Prompts of 4,000 to 129,000 tokens, temperature 0, wired memory of the Mac](charts/wired-length-long.png)

## Where Splash is ahead

| Figure | Request | Splash | Splash 1.9.1 | LWIE | LWIE against Splash | Standing | Processes | Replies |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| Memory of the process, GB | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 18.02 (17.94 to 18.11) | 18.82 (18.82 to 18.83) | +0.81 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.98 (17.92 to 18.04) | 18.82 (18.82 to 18.82) | +0.85 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.88 (17.83 to 17.99) | 18.83 (18.82 to 18.83) | +0.95 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.86 (17.77 to 17.99) | 18.83 (18.83 to 18.83) | +0.96 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-4k`, temperature 0 | as launched | 17.95 (17.93 to 18.00) | 18.84 (18.84 to 18.86) | +0.90 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-32k`, temperature 0 | as launched | 18.12 (18.11 to 18.12) | 19.11 (19.11 to 19.11) | +0.99 GB | Splash ahead | 4 | 4 |
| Memory of the process, GB | `code-100k`, temperature 0 | as launched | 18.85 (18.85 to 18.86) | 19.24 (19.24 to 19.39) | +0.39 GB | Splash ahead | 4 | 4 |
| Wired memory, GB | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 16.97 (16.96 to 17.02) | 18.50 (18.40 to 18.64) | +1.52 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 16.99 (16.96 to 17.02) | 18.51 (18.40 to 18.59) | +1.52 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 16.98 (16.83 to 17.02) | 18.56 (18.46 to 18.59) | +1.58 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.03 (16.98 to 17.15) | 18.53 (18.44 to 18.62) | +1.50 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-4k`, temperature 0 | as launched | 17.04 (17.00 to 17.04) | 18.57 (18.37 to 18.60) | +1.53 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-32k`, temperature 0 | as launched | 17.29 (17.29 to 17.30) | 18.87 (18.64 to 18.88) | +1.58 GB | Splash ahead | 4 | 4 |
| Wired memory, GB | `code-100k`, temperature 0 | as launched | 18.00 (17.99 to 18.02) | 19.03 (18.85 to 19.15) | +1.03 GB | Splash ahead | 4 | 4 |
| Wired memory, GB | `code-129k`, temperature 0 | as launched | 18.31 (18.22 to 18.40) | 19.03 (18.84 to 19.05) | +0.71 GB | Splash ahead | 4 | 4 |

## Side by side

The median of the replies, and in parentheses the lowest and the highest median of a process. Level: these ranges overlap. The 95% intervals in [all tables](README.md) are the stricter reading, so a point can be level here and have a difference there.

| Figure | Request | Splash | Splash 1.9.1 | LWIE | LWIE against Splash | Standing | Processes | Replies |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| Generation, tokens/s | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 106.4 (104.2 to 110.6) | 157.4 (156.2 to 165.9) | +48.0% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 118.3 (113.9 to 150.2) | 188.2 (184.4 to 222.5) | +59.1% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 103.6 (103.1 to 105.3) | 134.2 (132.3 to 136.1) | +29.6% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 104.5 (103.8 to 106.8) | 149.7 (146.2 to 151.8) | +43.2% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code`, temperature 0 | as launched | 120.7 (116.1 to 131.1) | 164.9 (161.8 to 169.4) | +36.7% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-new`, temperature 0 | as launched | 127.4 (126.7 to 128.1) | 192.8 (192.5 to 192.8) | +51.4% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `prose`, temperature 0 | as launched | 108.4 (107.0 to 111.5) | 135.0 (132.4 to 135.9) | +24.6% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `prose-new`, temperature 0 | as launched | 114.6 (109.5 to 119.7) | 151.6 (147.9 to 154.7) | +32.2% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-64`, temperature 0 | as launched | 125.2 (123.0 to 127.4) | 162.4 (162.4 to 165.4) | +29.7% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-256`, temperature 0 | as launched | 130.9 (114.6 to 150.8) | 182.5 (159.0 to 219.4) | +39.4% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-1k`, temperature 0 | as launched | 137.1 (131.0 to 141.9) | 238.5 (203.8 to 310.0) | +73.9% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-4k`, temperature 0 | as launched | 125.4 (115.3 to 132.5) | 182.2 (166.5 to 239.6) | +45.3% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `code-32k`, temperature 0 | as launched | 115.4 (111.0 to 117.3) | 151.3 (142.4 to 173.2) | +31.1% | LWIE ahead | 4 | 4 |
| Generation, tokens/s | `code-100k`, temperature 0 | as launched | 112.1 (102.1 to 119.3) | 129.2 (118.9 to 144.5) | +15.2% | level | 4 | 4 |
| Generation, tokens/s | `code-129k`, temperature 0 | as launched | 106.4 (101.3 to 119.2) | 129.6 (118.8 to 136.1) | +21.9% | level | 4 | 4 |
| Generation, tokens/s | `edit`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 194.1 (191.8 to 198.9) | 447.5 (444.4 to 451.2) | +130.6% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `edit-long`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 193.7 (192.2 to 195.5) | 467.8 (457.3 to 471.5) | +141.5% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `edit-prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 216.9 (211.5 to 219.2) | 428.2 (419.1 to 438.8) | +97.5% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `edit`, temperature 0 | as launched | 201.7 (200.6 to 202.6) | 475.6 (475.1 to 475.6) | +135.8% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `edit-long`, temperature 0 | as launched | 198.5 (197.6 to 199.0) | 478.8 (475.7 to 480.0) | +141.1% | LWIE ahead | 4 | 8 |
| Generation, tokens/s | `edit-prose`, temperature 0 | as launched | 223.5 (223.0 to 225.8) | 418.0 (415.6 to 424.4) | +87.0% | LWIE ahead | 4 | 8 |
| First token, s | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.51 (0.47 to 0.53) | 0.14 (0.14 to 0.14) | -73.1% | LWIE ahead | 4 | 8 |
| First token, s | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.52 (0.50 to 0.55) | 0.11 (0.11 to 0.13) | -77.8% | LWIE ahead | 4 | 8 |
| First token, s | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.35 (0.31 to 0.39) | 0.12 (0.11 to 0.12) | -66.8% | LWIE ahead | 4 | 8 |
| First token, s | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.51 (0.48 to 0.56) | 0.11 (0.11 to 0.11) | -78.7% | LWIE ahead | 4 | 8 |
| First token, s | `code`, temperature 0 | as launched | 0.54 (0.52 to 0.58) | 0.12 (0.12 to 0.13) | -77.4% | LWIE ahead | 4 | 8 |
| First token, s | `code-new`, temperature 0 | as launched | 0.50 (0.49 to 0.53) | 0.11 (0.11 to 0.12) | -77.5% | LWIE ahead | 4 | 8 |
| First token, s | `prose`, temperature 0 | as launched | 0.53 (0.51 to 0.55) | 0.12 (0.12 to 0.12) | -77.4% | LWIE ahead | 4 | 8 |
| First token, s | `prose-new`, temperature 0 | as launched | 0.58 (0.57 to 0.66) | 0.13 (0.13 to 0.13) | -77.7% | LWIE ahead | 4 | 8 |
| First token, s | `code-64`, temperature 0 | as launched | 0.58 (0.49 to 0.62) | 0.11 (0.11 to 0.11) | -81.0% | LWIE ahead | 4 | 8 |
| First token, s | `code-256`, temperature 0 | as launched | 0.67 (0.65 to 0.67) | 0.20 (0.19 to 0.20) | -70.6% | LWIE ahead | 4 | 8 |
| First token, s | `code-1k`, temperature 0 | as launched | 0.95 (0.94 to 0.96) | 0.45 (0.44 to 0.46) | -52.9% | LWIE ahead | 4 | 8 |
| First token, s | `code-4k`, temperature 0 | as launched | 1.51 (1.47 to 1.54) | 1.47 (1.47 to 1.50) | -2.5% | level | 4 | 8 |
| First token, s | `code-32k`, temperature 0 | as launched | 11.80 (11.74 to 11.86) | 11.32 (11.30 to 11.42) | -4.0% | LWIE ahead | 4 | 4 |
| First token, s | `code-100k`, temperature 0 | as launched | 37.12 (36.99 to 37.13) | 36.94 (36.88 to 37.04) | -0.5% | level | 4 | 4 |
| First token, s | `code-129k`, temperature 0 | as launched | 48.94 (48.66 to 49.87) | 48.28 (48.22 to 48.39) | -1.3% | LWIE ahead | 4 | 4 |
| First token, s | `edit`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.91 (0.88 to 0.91) | 0.38 (0.38 to 0.38) | -58.3% | LWIE ahead | 4 | 8 |
| First token, s | `edit-long`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 1.00 (1.00 to 1.01) | 0.48 (0.48 to 0.48) | -51.8% | LWIE ahead | 4 | 8 |
| First token, s | `edit-prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.80 (0.77 to 0.81) | 0.27 (0.27 to 0.28) | -66.0% | LWIE ahead | 4 | 8 |
| First token, s | `edit`, temperature 0 | as launched | 0.88 (0.88 to 0.88) | 0.37 (0.36 to 0.37) | -58.6% | LWIE ahead | 4 | 8 |
| First token, s | `edit-long`, temperature 0 | as launched | 0.97 (0.96 to 0.97) | 0.46 (0.45 to 0.46) | -52.9% | LWIE ahead | 4 | 8 |
| First token, s | `edit-prose`, temperature 0 | as launched | 0.82 (0.79 to 0.82) | 0.27 (0.27 to 0.27) | -66.7% | LWIE ahead | 4 | 8 |
| First token, s | `code-4k`, second turn, temperature 0 | as launched | 0.21 (0.15 to 0.23) | 0.10 (0.10 to 0.29) | -50.1% | level | 4 | 8 |
| First token, s | `code-32k`, second turn, temperature 0 | as launched | 0.25 (0.22 to 0.30) | 0.10 (0.10 to 0.11) | -58.7% | LWIE ahead | 4 | 4 |
| Whole request, s | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 10.11 (9.79 to 10.29) | 6.62 (6.32 to 6.69) | -34.5% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 9.15 (7.33 to 9.53) | 5.55 (4.93 to 5.67) | -39.4% | LWIE ahead | 4 | 8 |
| Whole request, s | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 10.19 (10.12 to 10.28) | 7.74 (7.64 to 7.85) | -24.0% | LWIE ahead | 4 | 8 |
| Whole request, s | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 10.28 (10.15 to 10.34) | 6.95 (6.85 to 7.11) | -32.5% | LWIE ahead | 4 | 8 |
| Whole request, s | `code`, temperature 0 | as launched | 9.00 (8.41 to 9.40) | 6.33 (6.17 to 6.45) | -29.7% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-new`, temperature 0 | as launched | 8.52 (8.49 to 8.60) | 5.42 (5.42 to 5.43) | -36.4% | LWIE ahead | 4 | 8 |
| Whole request, s | `prose`, temperature 0 | as launched | 9.97 (9.73 to 10.10) | 7.70 (7.65 to 7.84) | -22.9% | LWIE ahead | 4 | 8 |
| Whole request, s | `prose-new`, temperature 0 | as launched | 9.49 (9.15 to 9.93) | 6.88 (6.74 to 7.04) | -27.5% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-64`, temperature 0 | as launched | 8.76* (8.53 to 8.90) | 6.41 (6.31 to 6.41) | -26.8% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-256`, temperature 0 | as launched | 8.47 (7.58 to 9.58) | 5.80 (4.86 to 6.64) | -31.5% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-1k`, temperature 0 | as launched | 8.42 (8.16 to 8.78) | 4.76 (3.88 to 5.52) | -43.5% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-4k`, temperature 0 | as launched | 9.66 (9.27 to 10.38) | 7.10 (5.83 to 7.67) | -26.5% | LWIE ahead | 4 | 8 |
| Whole request, s | `code-32k`, temperature 0 | as launched | 20.66 (20.58 to 20.96) | 18.06 (17.33 to 18.53) | -12.6% | LWIE ahead | 4 | 4 |
| Whole request, s | `code-100k`, temperature 0 | as launched | 46.19 (45.68 to 47.15) | 44.86 (43.96 to 45.64) | -2.9% | LWIE ahead | 4 | 4 |
| Whole request, s | `code-129k`, temperature 0 | as launched | 58.89 (57.24 to 59.31) | 56.12 (55.91 to 56.95) | -4.7% | LWIE ahead | 4 | 4 |
| Whole request, s | `edit`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 4.03 (3.94 to 4.05) | 1.73 (1.72 to 1.75) | -56.9% | LWIE ahead | 4 | 8 |
| Whole request, s | `edit-long`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 6.28 (6.24 to 6.32) | 2.67 (2.65 to 2.72) | -57.5% | LWIE ahead | 4 | 8 |
| Whole request, s | `edit-prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 2.79 (2.76 to 2.85) | 1.28 (1.26 to 1.30) | -54.0% | LWIE ahead | 4 | 8 |
| Whole request, s | `edit`, temperature 0 | as launched | 3.88 (3.87 to 3.89) | 1.64 (1.63 to 1.64) | -57.8% | LWIE ahead | 4 | 8 |
| Whole request, s | `edit-long`, temperature 0 | as launched | 6.12 (6.11 to 6.15) | 2.60 (2.59 to 2.61) | -57.6% | LWIE ahead | 4 | 8 |
| Whole request, s | `edit-prose`, temperature 0 | as launched | 2.74 (2.71 to 2.75) | 1.30 (1.29 to 1.31) | -52.6% | LWIE ahead | 4 | 8 |
| Memory of the process, GB | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 18.02 (17.94 to 18.11) | 18.82 (18.82 to 18.83) | +0.81 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.98 (17.92 to 18.04) | 18.82 (18.82 to 18.82) | +0.85 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.88 (17.83 to 17.99) | 18.83 (18.82 to 18.83) | +0.95 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.86 (17.77 to 17.99) | 18.83 (18.83 to 18.83) | +0.96 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-4k`, temperature 0 | as launched | 17.95 (17.93 to 18.00) | 18.84 (18.84 to 18.86) | +0.90 GB | Splash ahead | 4 | 8 |
| Memory of the process, GB | `code-32k`, temperature 0 | as launched | 18.12 (18.11 to 18.12) | 19.11 (19.11 to 19.11) | +0.99 GB | Splash ahead | 4 | 4 |
| Memory of the process, GB | `code-100k`, temperature 0 | as launched | 18.85 (18.85 to 18.86) | 19.24 (19.24 to 19.39) | +0.39 GB | Splash ahead | 4 | 4 |
| Memory of the process, GB | `code-129k`, temperature 0 | as launched | 19.30 (19.29 to 19.31) | 19.24 (19.24 to 19.29) | -0.06 GB | LWIE ahead | 4 | 4 |
| Wired memory, GB | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 16.97 (16.96 to 17.02) | 18.50 (18.40 to 18.64) | +1.52 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 16.99 (16.96 to 17.02) | 18.51 (18.40 to 18.59) | +1.52 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 16.98 (16.83 to 17.02) | 18.56 (18.46 to 18.59) | +1.58 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.03 (16.98 to 17.15) | 18.53 (18.44 to 18.62) | +1.50 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-4k`, temperature 0 | as launched | 17.04 (17.00 to 17.04) | 18.57 (18.37 to 18.60) | +1.53 GB | Splash ahead | 4 | 8 |
| Wired memory, GB | `code-32k`, temperature 0 | as launched | 17.29 (17.29 to 17.30) | 18.87 (18.64 to 18.88) | +1.58 GB | Splash ahead | 4 | 4 |
| Wired memory, GB | `code-100k`, temperature 0 | as launched | 18.00 (17.99 to 18.02) | 19.03 (18.85 to 19.15) | +1.03 GB | Splash ahead | 4 | 4 |
| Wired memory, GB | `code-129k`, temperature 0 | as launched | 18.31 (18.22 to 18.40) | 19.03 (18.84 to 19.05) | +0.71 GB | Splash ahead | 4 | 4 |

## Swap

| Process | Engine | Before, MiB | Highest, MiB | After, MiB |
| --- | --- | ---: | ---: | ---: |
| depth-discarded-splash-1 | Splash | 629 | 629 | 629 |
| depth-splash-1 | Splash | 629 | 629 | 629 |
| depth-lwie-1 | LWIE | 629 | 629 | 629 |
| depth-discarded-lwie-1 | LWIE | 629 | 629 | 629 |
| depth-lwie-2 | LWIE | 629 | 629 | 629 |
| depth-splash-2 | Splash | 629 | 629 | 629 |
| depth-splash-3 | Splash | 629 | 629 | 629 |
| depth-lwie-3 | LWIE | 629 | 629 | 629 |
| depth-lwie-4 | LWIE | 629 | 629 | 629 |
| depth-splash-4 | Splash | 629 | 629 | 629 |
| main-splash-1 | Splash | 629 | 629 | 629 |
| main-lwie-1 | LWIE | 629 | 629 | 629 |
| main-lwie-2 | LWIE | 629 | 629 | 629 |
| main-splash-2 | Splash | 629 | 629 | 629 |
| main-splash-3 | Splash | 629 | 629 | 629 |
| main-lwie-3 | LWIE | 629 | 629 | 629 |
| main-lwie-4 | LWIE | 629 | 629 | 629 |
| main-splash-4 | Splash | 629 | 629 | 629 |
| repeat-splash-1 | Splash | 629 | 629 | 629 |
| repeat-lwie-1 | LWIE | 629 | 629 | 629 |
| repeat-lwie-2 | LWIE | 629 | 629 | 629 |
| repeat-splash-2 | Splash | 629 | 629 | 629 |
| repeat-splash-3 | Splash | 629 | 629 | 629 |
| repeat-lwie-3 | LWIE | 629 | 629 | 629 |
| repeat-lwie-4 | LWIE | 629 | 629 | 629 |
| repeat-splash-4 | Splash | 629 | 629 | 629 |
| depth-turns-discarded-splash-1 | Splash | 629 | 629 | 629 |
| depth-turns-splash-1 | Splash | 629 | 629 | 629 |
| depth-turns-lwie-1 | LWIE | 629 | 630 | 630 |
| depth-turns-lwie-2 | LWIE | 630 | 630 | 630 |
| depth-turns-splash-2 | Splash | 630 | 630 | 630 |
| depth-turns-splash-3 | Splash | 630 | 630 | 630 |
| depth-turns-lwie-3 | LWIE | 630 | 630 | 630 |
| depth-turns-lwie-4 | LWIE | 630 | 630 | 630 |
| depth-turns-splash-4 | Splash | 630 | 630 | 630 |
