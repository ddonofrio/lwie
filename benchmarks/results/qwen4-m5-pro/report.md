# LWIE and Splash on Qwen4-35B-A3B

[Method](../../qwen4-comparison.md) · [All tables](README.md) · [Every reply](visits.tsv)

**What was measured.** LWIE at commit [`0e2ab156f830edb3e2ce5f7168160c4364df708c`](https://github.com/ddonofrio/lwie/tree/0e2ab156f830edb3e2ce5f7168160c4364df708c) and Splash 1.9.1 at `4250b866`, both with Qwen4-35B-A3B UD-IQ4_XS, one request at a time, on a Mac mini with M5 Pro and 24 GB, on 26 and 27 December 2026. LWIE guesses with incoai's DFlash2 draft and Splash with the draft of its own launch. The clock was watched by [the steady testbed](../../steady.md), with the fan at its maximum.

**That commit is not `main`.** It joins pull requests before they were merged. Against `main` at 0.54.3-alpha (`36597bab`) it also has:

- `router_near` and `router_direct` (issue 211), on in every reply here. They give the same bits in less time. Their own measurement gives 2.1 ms less to the first token at 1,025 tokens, 8.9 at 4,000 and 49 at 32,000, so `main` should be slower by about that, which by arithmetic changes no standing here.
- The reuse of a prompt's start (pull request 132), turned off here.
- The passes and the SSD reads of each reply that the service reports for this comparison (pull request 135).
- Forms that are off: commands before their turn (issue 123), expert tiles of 16 rows (issue 139), a shorter recurrent step (issue 160).

`main` itself was not measured.

**Its settings are not the default ones.** LWIE ran with prefix reuse off (`prefix_snapshots` 0) and without the file of expert uses. By default it keeps up to three copies of a prompt's state, which take the place of up to 117 experts, and fills its store from that file. The default was not measured, so its speed and its memory against the ceiling are not known from this report. [Issue #95](https://github.com/ddonofrio/lwie/issues/95) stays open for those runs.

**The memory ceiling** of 20.03 GB is Splash's peak at 100,000 tokens in [the baseline](../qwen4-splash-baseline/README.md) plus 1 GB, one limit for every length. At shorter prompts LWIE can therefore use more than 1 GB above Splash and stay under it.

**Two rules of the plan are not met.** Swap must not grow, and it grew in both engines: in LWIE by 0.1 to 4.4 MiB in 17 of the 40 counted processes and by 125.9 MiB in one that is not counted, in Splash by 191.3 MiB in one of the 48 counted. The rule stays as it was set, so the memory goal fails. [Issue #236](https://github.com/ddonofrio/lwie/issues/236) looks for the cause. And after the last block of visits that the plan allows, half of the 95% interval is 4.91 tokens/s on `code-new`, where 3.5 were wanted, and 2.55 on `code`, where 2.5 were. Both differences are more than ten times as large.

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

## Whole request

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
| Memory of the process, GB | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.87 (17.76 to 17.92) | 19.22 (19.22 to 19.24) | +1.35 GB | Splash ahead | 24 | 192 |
| Memory of the process, GB | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.87 (17.76 to 17.92) | 19.22 (19.22 to 19.26) | +1.35 GB | Splash ahead | 24 | 192 |
| Memory of the process, GB | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.87 (17.76 to 17.87) | 19.22 (19.22 to 19.22) | +1.35 GB | Splash ahead | 8 | 64 |
| Memory of the process, GB | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.86 (17.76 to 17.88) | 19.22 (19.22 to 19.22) | +1.37 GB | Splash ahead | 8 | 64 |
| Memory of the process, GB | `code-4k`, temperature 0 | as launched | 17.89 (17.88 to 17.97) | 19.24 (19.23 to 19.30) | +1.35 GB | Splash ahead | 8 | 16 |
| Memory of the process, GB | `code-32k`, temperature 0 | as launched | 18.12 (18.11 to 18.13) | 19.24 (19.24 to 19.28) | +1.12 GB | Splash ahead | 8 | 8 |
| Memory of the process, GB | `code-100k`, temperature 0 | as launched | 18.86 (18.85 to 18.87) | 19.25 (19.25 to 19.25) | +0.39 GB | Splash ahead | 8 | 8 |
| Wired memory, GB | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.04 (16.92 to 17.09) | 18.98 (18.77 to 19.05) | +1.94 GB | Splash ahead | 24 | 192 |
| Wired memory, GB | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.05 (16.93 to 17.10) | 18.96 (18.76 to 19.05) | +1.91 GB | Splash ahead | 24 | 192 |
| Wired memory, GB | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 16.99 (16.90 to 17.07) | 19.01 (18.76 to 19.06) | +2.02 GB | Splash ahead | 8 | 64 |
| Wired memory, GB | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.00 (16.93 to 17.07) | 19.01 (18.76 to 19.04) | +2.01 GB | Splash ahead | 8 | 64 |
| Wired memory, GB | `code-4k`, temperature 0 | as launched | 17.05 (17.00 to 17.09) | 18.91 (18.80 to 19.04) | +1.86 GB | Splash ahead | 8 | 16 |
| Wired memory, GB | `code-32k`, temperature 0 | as launched | 17.28 (17.16 to 17.35) | 18.90 (18.80 to 19.04) | +1.62 GB | Splash ahead | 8 | 8 |
| Wired memory, GB | `code-100k`, temperature 0 | as launched | 18.00 (17.85 to 18.08) | 18.91 (18.80 to 19.14) | +0.91 GB | Splash ahead | 8 | 8 |
| Wired memory, GB | `code-129k`, temperature 0 | as launched | 18.42 (18.13 to 18.50) | 18.92 (18.82 to 19.12) | +0.50 GB | Splash ahead | 8 | 8 |

## Side by side

The median of the replies, and in parentheses the lowest and the highest median of a process. Level: these ranges overlap. The 95% intervals in [all tables](README.md) are the stricter reading, so a point can be level here and have a difference there.

| Figure | Request | Splash | Splash 1.9.1 | LWIE | LWIE against Splash | Standing | Processes | Replies |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| Generation, tokens/s | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 110.3 (107.6 to 116.4) | 164.2 (158.0 to 169.7) | +48.8% | LWIE ahead | 24 | 192 |
| Generation, tokens/s | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 112.8 (108.3 to 117.6) | 177.7 (171.1 to 189.0) | +57.6% | LWIE ahead | 24 | 192 |
| Generation, tokens/s | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 101.5 (100.7 to 102.1) | 135.4 (133.5 to 137.3) | +33.4% | LWIE ahead | 8 | 64 |
| Generation, tokens/s | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 104.4 (103.3 to 106.4) | 144.8 (143.6 to 148.0) | +38.7% | LWIE ahead | 8 | 64 |
| Generation, tokens/s | `code`, temperature 0 | as launched | 121.9 (120.7 to 123.1) | 167.8 (162.3 to 176.0) | +37.6% | LWIE ahead | 8 | 64 |
| Generation, tokens/s | `code-new`, temperature 0 | as launched | 123.9 (117.6 to 127.0) | 196.3 (193.6 to 198.6) | +58.5% | LWIE ahead | 8 | 64 |
| Generation, tokens/s | `prose`, temperature 0 | as launched | 114.1 (112.9 to 116.3) | 136.5 (135.7 to 138.3) | +19.6% | LWIE ahead | 8 | 64 |
| Generation, tokens/s | `prose-new`, temperature 0 | as launched | 118.4 (116.8 to 121.8) | 150.6 (148.6 to 155.1) | +27.3% | LWIE ahead | 8 | 64 |
| Generation, tokens/s | `code-64`, temperature 0 | as launched | 120.4 (116.2 to 127.9) | 164.5 (158.5 to 180.3) | +36.7% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `code-256`, temperature 0 | as launched | 123.7 (116.8 to 137.4) | 192.0 (175.9 to 219.6) | +55.2% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `code-1k`, temperature 0 | as launched | 130.0 (123.5 to 166.8) | 211.3 (196.8 to 238.9) | +62.5% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `code-4k`, temperature 0 | as launched | 116.7 (112.4 to 138.4) | 176.2 (149.6 to 252.2) | +51.1% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `code-32k`, temperature 0 | as launched | 112.5 (101.8 to 120.4) | 150.1 (142.4 to 178.1) | +33.5% | LWIE ahead | 8 | 8 |
| Generation, tokens/s | `code-100k`, temperature 0 | as launched | 110.1 (97.3 to 127.3) | 136.8 (128.2 to 155.3) | +24.2% | LWIE ahead | 8 | 8 |
| Generation, tokens/s | `code-129k`, temperature 0 | as launched | 108.3 (99.7 to 117.0) | 131.1 (119.0 to 150.7) | +21.1% | LWIE ahead | 8 | 8 |
| Generation, tokens/s | `edit`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 206.7 (205.4 to 211.9) | 477.7 (471.4 to 483.6) | +131.1% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `edit`, temperature 1.0, top-p 0.95, top-k 20 | all rows verified | 206.2 (203.6 to 209.1) | 477.7 (471.4 to 483.6) | +131.7% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `edit-long`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 195.7 (192.7 to 199.9) | 467.1 (460.5 to 471.9) | +138.7% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `edit-long`, temperature 1.0, top-p 0.95, top-k 20 | all rows verified | 194.4 (190.4 to 197.9) | 467.1 (460.5 to 471.9) | +140.3% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `edit-prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 217.6 (216.4 to 221.5) | 419.6 (416.7 to 424.9) | +92.8% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `edit-prose`, temperature 1.0, top-p 0.95, top-k 20 | all rows verified | 219.0 (209.2 to 221.3) | 419.6 (416.7 to 424.9) | +91.6% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `edit`, temperature 0 | as launched | 210.3 (209.2 to 210.8) | 479.1 (478.9 to 480.9) | +127.8% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `edit`, temperature 0 | all rows verified | 209.1 (208.8 to 210.5) | 479.1 (478.9 to 480.9) | +129.1% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `edit-long`, temperature 0 | as launched | 201.5 (199.8 to 202.5) | 484.0 (483.2 to 484.9) | +140.2% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `edit-long`, temperature 0 | all rows verified | 199.7 (199.1 to 200.9) | 484.0 (483.2 to 484.9) | +142.4% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `edit-prose`, temperature 0 | as launched | 313.0 (306.8 to 316.8) | 429.2 (428.4 to 429.7) | +37.1% | LWIE ahead | 8 | 16 |
| Generation, tokens/s | `edit-prose`, temperature 0 | all rows verified | 305.5 (300.3 to 311.0) | 429.2 (428.4 to 429.7) | +40.5% | LWIE ahead | 8 | 16 |
| First token, s | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.55 (0.53 to 0.58) | 0.14 (0.13 to 0.17) | -74.8% | LWIE ahead | 24 | 192 |
| First token, s | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.52 (0.51 to 0.57) | 0.13 (0.13 to 0.17) | -75.1% | LWIE ahead | 24 | 192 |
| First token, s | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.54 (0.52 to 0.56) | 0.13 (0.12 to 0.19) | -75.3% | LWIE ahead | 8 | 64 |
| First token, s | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.56 (0.54 to 0.62) | 0.15 (0.15 to 0.20) | -72.4% | LWIE ahead | 8 | 64 |
| First token, s | `code`, temperature 0 | as launched | 0.41 (0.39 to 0.46) | 0.13 (0.12 to 0.17) | -68.9% | LWIE ahead | 8 | 64 |
| First token, s | `code-new`, temperature 0 | as launched | 0.43 (0.40 to 0.47) | 0.13 (0.12 to 0.17) | -69.9% | LWIE ahead | 8 | 64 |
| First token, s | `prose`, temperature 0 | as launched | 0.27 (0.26 to 0.33) | 0.12 (0.12 to 0.15) | -55.3% | LWIE ahead | 8 | 64 |
| First token, s | `prose-new`, temperature 0 | as launched | 0.31 (0.30 to 0.38) | 0.13 (0.12 to 0.17) | -59.2% | LWIE ahead | 8 | 64 |
| First token, s | `code-64`, temperature 0 | as launched | 0.56 (0.52 to 0.65) | 0.12 (0.12 to 0.13) | -78.0% | LWIE ahead | 8 | 16 |
| First token, s | `code-256`, temperature 0 | as launched | 0.66 (0.61 to 0.69) | 0.22 (0.20 to 0.25) | -67.4% | LWIE ahead | 8 | 16 |
| First token, s | `code-1k`, temperature 0 | as launched | 0.93 (0.90 to 0.95) | 0.46 (0.45 to 0.47) | -50.4% | LWIE ahead | 8 | 16 |
| First token, s | `code-4k`, temperature 0 | as launched | 1.52 (1.48 to 1.56) | 1.51 (1.48 to 1.55) | -0.4% | level | 8 | 16 |
| First token, s | `code-32k`, temperature 0 | as launched | 11.86 (11.69 to 12.57) | 11.36 (11.28 to 11.41) | -4.2% | LWIE ahead | 8 | 8 |
| First token, s | `code-100k`, temperature 0 | as launched | 37.20 (37.09 to 37.27) | 37.12 (36.86 to 37.26) | -0.2% | level | 8 | 8 |
| First token, s | `code-129k`, temperature 0 | as launched | 49.18 (48.65 to 49.70) | 48.45 (48.32 to 48.58) | -1.5% | LWIE ahead | 8 | 8 |
| First token, s | `edit`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.85 (0.83 to 0.87) | 0.39 (0.38 to 0.39) | -54.4% | LWIE ahead | 8 | 16 |
| First token, s | `edit`, temperature 1.0, top-p 0.95, top-k 20 | all rows verified | 0.84 (0.82 to 0.86) | 0.39 (0.38 to 0.39) | -54.0% | LWIE ahead | 8 | 16 |
| First token, s | `edit-long`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.99 (0.99 to 1.00) | 0.49 (0.49 to 0.49) | -50.6% | LWIE ahead | 8 | 16 |
| First token, s | `edit-long`, temperature 1.0, top-p 0.95, top-k 20 | all rows verified | 1.00 (0.99 to 1.01) | 0.49 (0.49 to 0.49) | -51.0% | LWIE ahead | 8 | 16 |
| First token, s | `edit-prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 0.83 (0.80 to 0.84) | 0.33 (0.33 to 0.35) | -60.0% | LWIE ahead | 8 | 16 |
| First token, s | `edit-prose`, temperature 1.0, top-p 0.95, top-k 20 | all rows verified | 0.84 (0.82 to 0.86) | 0.33 (0.33 to 0.35) | -60.7% | LWIE ahead | 8 | 16 |
| First token, s | `edit`, temperature 0 | as launched | 0.85 (0.84 to 0.87) | 0.38 (0.37 to 0.38) | -55.7% | LWIE ahead | 8 | 16 |
| First token, s | `edit`, temperature 0 | all rows verified | 0.86 (0.85 to 0.87) | 0.38 (0.37 to 0.38) | -55.9% | LWIE ahead | 8 | 16 |
| First token, s | `edit-long`, temperature 0 | as launched | 0.95 (0.94 to 0.96) | 0.48 (0.47 to 0.48) | -49.9% | LWIE ahead | 8 | 16 |
| First token, s | `edit-long`, temperature 0 | all rows verified | 0.95 (0.94 to 0.96) | 0.48 (0.47 to 0.48) | -49.8% | LWIE ahead | 8 | 16 |
| First token, s | `edit-prose`, temperature 0 | as launched | 0.57 (0.55 to 0.60) | 0.28 (0.28 to 0.29) | -50.4% | LWIE ahead | 8 | 16 |
| First token, s | `edit-prose`, temperature 0 | all rows verified | 0.59 (0.57 to 0.61) | 0.28 (0.28 to 0.29) | -52.2% | LWIE ahead | 8 | 16 |
| Whole request, s | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 9.84 (9.39 to 10.08) | 6.38 (6.17 to 6.61) | -35.2% | LWIE ahead | 24 | 192 |
| Whole request, s | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 9.63 (9.19 to 9.99) | 5.89 (5.55 to 6.11) | -38.8% | LWIE ahead | 24 | 192 |
| Whole request, s | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 10.63 (10.55 to 10.72) | 7.74 (7.58 to 7.87) | -27.2% | LWIE ahead | 8 | 64 |
| Whole request, s | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 10.38 (10.21 to 10.47) | 7.22 (7.07 to 7.28) | -30.5% | LWIE ahead | 8 | 64 |
| Whole request, s | `code`, temperature 0 | as launched | 8.83 (8.77 to 8.92) | 6.23 (5.94 to 6.43) | -29.4% | LWIE ahead | 8 | 64 |
| Whole request, s | `code-new`, temperature 0 | as launched | 8.66 (8.50 to 9.16) | 5.34 (5.28 to 5.45) | -38.3% | LWIE ahead | 8 | 64 |
| Whole request, s | `prose`, temperature 0 | as launched | 9.24 (9.11 to 9.31) | 7.62 (7.53 to 7.66) | -17.6% | LWIE ahead | 8 | 64 |
| Whole request, s | `prose-new`, temperature 0 | as launched | 8.93 (8.75 to 9.14) | 6.92 (6.72 to 7.05) | -22.6% | LWIE ahead | 8 | 64 |
| Whole request, s | `code-64`, temperature 0 | as launched | 9.15 (5.91 to 9.43) | 6.34 (5.79 to 6.58) | -30.7% | level | 8 | 16 |
| Whole request, s | `code-256`, temperature 0 | as launched | 8.94 (8.10 to 9.44) | 5.53 (4.88 to 6.06) | -38.1% | LWIE ahead | 8 | 16 |
| Whole request, s | `code-1k`, temperature 0 | as launched | 8.78 (7.08 to 9.20) | 5.30 (4.87 to 5.68) | -39.7% | LWIE ahead | 8 | 16 |
| Whole request, s | `code-4k`, temperature 0 | as launched | 10.27 (8.98 to 10.64) | 7.31 (5.79 to 8.43) | -28.8% | LWIE ahead | 8 | 16 |
| Whole request, s | `code-32k`, temperature 0 | as launched | 21.12 (20.19 to 21.91) | 18.18 (17.15 to 18.58) | -13.9% | LWIE ahead | 8 | 8 |
| Whole request, s | `code-100k`, temperature 0 | as launched | 46.54 (45.17 to 47.60) | 44.48 (43.73 to 45.20) | -4.4% | level | 8 | 8 |
| Whole request, s | `code-129k`, temperature 0 | as launched | 58.80 (57.40 to 59.67) | 56.30 (55.19 to 57.17) | -4.2% | LWIE ahead | 8 | 8 |
| Whole request, s | `edit`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 3.80 (3.72 to 3.82) | 1.66 (1.63 to 1.67) | -56.4% | LWIE ahead | 8 | 16 |
| Whole request, s | `edit`, temperature 1.0, top-p 0.95, top-k 20 | all rows verified | 3.80 (3.73 to 3.86) | 1.66 (1.63 to 1.67) | -56.4% | LWIE ahead | 8 | 16 |
| Whole request, s | `edit-long`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 6.23 (6.11 to 6.31) | 2.68 (2.66 to 2.72) | -57.0% | LWIE ahead | 8 | 16 |
| Whole request, s | `edit-long`, temperature 1.0, top-p 0.95, top-k 20 | all rows verified | 6.27 (6.17 to 6.37) | 2.68 (2.66 to 2.72) | -57.2% | LWIE ahead | 8 | 16 |
| Whole request, s | `edit-prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 2.79 (2.77 to 2.81) | 1.36 (1.35 to 1.38) | -51.3% | LWIE ahead | 8 | 16 |
| Whole request, s | `edit-prose`, temperature 1.0, top-p 0.95, top-k 20 | all rows verified | 2.83 (2.80 to 2.90) | 1.36 (1.35 to 1.38) | -51.9% | LWIE ahead | 8 | 16 |
| Whole request, s | `edit`, temperature 0 | as launched | 3.75 (3.73 to 3.76) | 1.64 (1.63 to 1.64) | -56.2% | LWIE ahead | 8 | 16 |
| Whole request, s | `edit`, temperature 0 | all rows verified | 3.76 (3.74 to 3.77) | 1.64 (1.63 to 1.64) | -56.4% | LWIE ahead | 8 | 16 |
| Whole request, s | `edit-long`, temperature 0 | as launched | 6.03 (6.00 to 6.07) | 2.59 (2.59 to 2.59) | -57.1% | LWIE ahead | 8 | 16 |
| Whole request, s | `edit-long`, temperature 0 | all rows verified | 6.07 (6.04 to 6.10) | 2.59 (2.59 to 2.59) | -57.3% | LWIE ahead | 8 | 16 |
| Whole request, s | `edit-prose`, temperature 0 | as launched | 1.94 (1.91 to 2.00) | 1.29 (1.28 to 1.29) | -33.6% | LWIE ahead | 8 | 16 |
| Whole request, s | `edit-prose`, temperature 0 | all rows verified | 2.01 (1.95 to 2.03) | 1.29 (1.28 to 1.29) | -35.9% | LWIE ahead | 8 | 16 |
| Memory of the process, GB | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.87 (17.76 to 17.92) | 19.22 (19.22 to 19.24) | +1.35 GB | Splash ahead | 24 | 192 |
| Memory of the process, GB | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.87 (17.76 to 17.92) | 19.22 (19.22 to 19.26) | +1.35 GB | Splash ahead | 24 | 192 |
| Memory of the process, GB | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.87 (17.76 to 17.87) | 19.22 (19.22 to 19.22) | +1.35 GB | Splash ahead | 8 | 64 |
| Memory of the process, GB | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.86 (17.76 to 17.88) | 19.22 (19.22 to 19.22) | +1.37 GB | Splash ahead | 8 | 64 |
| Memory of the process, GB | `code-4k`, temperature 0 | as launched | 17.89 (17.88 to 17.97) | 19.24 (19.23 to 19.30) | +1.35 GB | Splash ahead | 8 | 16 |
| Memory of the process, GB | `code-32k`, temperature 0 | as launched | 18.12 (18.11 to 18.13) | 19.24 (19.24 to 19.28) | +1.12 GB | Splash ahead | 8 | 8 |
| Memory of the process, GB | `code-100k`, temperature 0 | as launched | 18.86 (18.85 to 18.87) | 19.25 (19.25 to 19.25) | +0.39 GB | Splash ahead | 8 | 8 |
| Memory of the process, GB | `code-129k`, temperature 0 | as launched | 19.30 (19.29 to 19.32) | 19.25 (19.25 to 19.25) | -0.05 GB | LWIE ahead | 8 | 8 |
| Wired memory, GB | `code`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.04 (16.92 to 17.09) | 18.98 (18.77 to 19.05) | +1.94 GB | Splash ahead | 24 | 192 |
| Wired memory, GB | `code-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.05 (16.93 to 17.10) | 18.96 (18.76 to 19.05) | +1.91 GB | Splash ahead | 24 | 192 |
| Wired memory, GB | `prose`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 16.99 (16.90 to 17.07) | 19.01 (18.76 to 19.06) | +2.02 GB | Splash ahead | 8 | 64 |
| Wired memory, GB | `prose-new`, temperature 1.0, top-p 0.95, top-k 20 | as launched | 17.00 (16.93 to 17.07) | 19.01 (18.76 to 19.04) | +2.01 GB | Splash ahead | 8 | 64 |
| Wired memory, GB | `code-4k`, temperature 0 | as launched | 17.05 (17.00 to 17.09) | 18.91 (18.80 to 19.04) | +1.86 GB | Splash ahead | 8 | 16 |
| Wired memory, GB | `code-32k`, temperature 0 | as launched | 17.28 (17.16 to 17.35) | 18.90 (18.80 to 19.04) | +1.62 GB | Splash ahead | 8 | 8 |
| Wired memory, GB | `code-100k`, temperature 0 | as launched | 18.00 (17.85 to 18.08) | 18.91 (18.80 to 19.14) | +0.91 GB | Splash ahead | 8 | 8 |
| Wired memory, GB | `code-129k`, temperature 0 | as launched | 18.42 (18.13 to 18.50) | 18.92 (18.82 to 19.12) | +0.50 GB | Splash ahead | 8 | 8 |

## Swap

| Process | Engine | Before, MiB | Highest, MiB | After, MiB |
| --- | --- | ---: | ---: | ---: |
| depth-discarded-splash-1 | Splash | 758 | 758 | 758 |
| depth-splash-1 | Splash | 758 | 758 | 758 |
| depth-lwie-1 | LWIE | 758 | 758 | 566 |
| depth-lwie-2 | LWIE | 566 | 567 | 559 |
| depth-splash-2 | Splash | 559 | 559 | 559 |
| depth-splash-3 | Splash | 559 | 559 | 559 |
| depth-lwie-3 | LWIE | 559 | 559 | 559 |
| depth-lwie-4 | LWIE | 559 | 560 | 560 |
| depth-splash-4 | Splash | 560 | 560 | 560 |
| main-discarded-splash-1 | Splash | 560 | 560 | 560 |
| main-splash-1 | Splash | 560 | 560 | 560 |
| main-lwie-1 | LWIE | 560 | 560 | 560 |
| main-lwie-2 | LWIE | 560 | 560 | 560 |
| main-splash-2 | Splash | 560 | 560 | 560 |
| main-splash-3 | Splash | 560 | 751 | 591 |
| main-lwie-3 | LWIE | 591 | 591 | 583 |
| main-lwie-4 | LWIE | 583 | 583 | 575 |
| main-discarded-lwie-1 | LWIE | 335 | 461 | 461 |
| main-splash-4 | Splash | 461 | 461 | 461 |
| repeat-discarded-splash-1 | Splash | 461 | 461 | 461 |
| repeat-discarded-splash-1~2 | Splash | 461 | 461 | 461 |
| depth-discarded-splash-1~2 | Splash | 437 | 437 | 437 |
| depth-splash-5 | Splash | 437 | 437 | 437 |
| depth-lwie-5 | LWIE | 437 | 437 | 437 |
| depth-lwie-6 | LWIE | 437 | 437 | 437 |
| depth-splash-6 | Splash | 437 | 437 | 437 |
| depth-splash-7 | Splash | 437 | 437 | 437 |
| depth-lwie-7 | LWIE | 437 | 437 | 437 |
| depth-lwie-8 | LWIE | 437 | 437 | 437 |
| depth-splash-8 | Splash | 437 | 437 | 437 |
| main-discarded-splash-1~2 | Splash | 437 | 437 | 437 |
| main-splash-5 | Splash | 437 | 437 | 437 |
| main-lwie-5 | LWIE | 437 | 438 | 438 |
| main-lwie-6 | LWIE | 438 | 439 | 439 |
| main-splash-6 | Splash | 439 | 439 | 431 |
| main-splash-7 | Splash | 431 | 431 | 431 |
| main-lwie-7 | LWIE | 431 | 431 | 431 |
| main-lwie-8 | LWIE | 431 | 431 | 431 |
| main-splash-8 | Splash | 431 | 431 | 431 |
| extra1-splash-1 | Splash | 431 | 431 | 431 |
| extra1-lwie-1 | LWIE | 431 | 432 | 432 |
| extra1-lwie-2 | LWIE | 432 | 432 | 432 |
| extra1-splash-2 | Splash | 432 | 432 | 432 |
| extra1-splash-3 | Splash | 432 | 432 | 432 |
| extra1-lwie-3 | LWIE | 432 | 432 | 424 |
| extra1-lwie-4 | LWIE | 424 | 424 | 424 |
| extra1-splash-4 | Splash | 424 | 424 | 424 |
| extra2-splash-1 | Splash | 424 | 424 | 424 |
| extra2-lwie-1 | LWIE | 424 | 424 | 424 |
| extra2-lwie-2 | LWIE | 424 | 424 | 424 |
| extra2-splash-2 | Splash | 424 | 424 | 424 |
| extra2-splash-3 | Splash | 424 | 424 | 424 |
| extra2-lwie-3 | LWIE | 424 | 425 | 425 |
| extra2-lwie-4 | LWIE | 425 | 425 | 425 |
| extra2-splash-4 | Splash | 425 | 425 | 425 |
| extra3-splash-1 | Splash | 425 | 425 | 425 |
| extra3-lwie-1 | LWIE | 425 | 426 | 426 |
| extra3-lwie-2 | LWIE | 426 | 430 | 430 |
| extra3-splash-2 | Splash | 430 | 430 | 430 |
| extra3-splash-3 | Splash | 430 | 430 | 430 |
| extra3-lwie-3 | LWIE | 430 | 431 | 431 |
| extra3-lwie-4 | LWIE | 431 | 431 | 431 |
| extra3-splash-4 | Splash | 431 | 431 | 431 |
| extra4-splash-1 | Splash | 431 | 431 | 431 |
| extra4-lwie-1 | LWIE | 431 | 431 | 431 |
| extra4-lwie-2 | LWIE | 431 | 431 | 431 |
| extra4-splash-2 | Splash | 431 | 431 | 431 |
| extra4-splash-3 | Splash | 431 | 431 | 431 |
| extra4-lwie-3 | LWIE | 431 | 431 | 431 |
| extra4-lwie-4 | LWIE | 431 | 432 | 432 |
| extra4-splash-4 | Splash | 432 | 432 | 432 |
| repeat-discarded-splash-1~3 | Splash | 432 | 432 | 432 |
| repeat-splash-1~3 | Splash | 432 | 432 | 432 |
| repeat-lwie-1 | LWIE | 432 | 433 | 433 |
| repeat-splash-all-1 | Splash | 433 | 433 | 433 |
| repeat-splash-2 | Splash | 433 | 433 | 433 |
| repeat-splash-all-2 | Splash | 433 | 433 | 433 |
| repeat-lwie-2 | LWIE | 433 | 433 | 433 |
| repeat-splash-3 | Splash | 433 | 433 | 433 |
| repeat-splash-all-3 | Splash | 433 | 433 | 433 |
| repeat-lwie-3 | LWIE | 433 | 433 | 433 |
| repeat-lwie-4 | LWIE | 433 | 433 | 433 |
| repeat-splash-all-4 | Splash | 433 | 433 | 433 |
| repeat-splash-4 | Splash | 433 | 433 | 433 |
| repeat-splash-5 | Splash | 433 | 433 | 433 |
| repeat-lwie-5 | LWIE | 433 | 434 | 434 |
| repeat-splash-all-5 | Splash | 434 | 434 | 434 |
| repeat-splash-all-6 | Splash | 434 | 434 | 434 |
| repeat-splash-6 | Splash | 434 | 434 | 434 |
| repeat-lwie-6 | LWIE | 434 | 434 | 434 |
| repeat-lwie-7 | LWIE | 434 | 434 | 434 |
| repeat-splash-7 | Splash | 434 | 434 | 434 |
| repeat-splash-all-7 | Splash | 434 | 434 | 434 |
| repeat-splash-all-8 | Splash | 434 | 434 | 434 |
| repeat-lwie-8 | LWIE | 434 | 434 | 434 |
| repeat-splash-8 | Splash | 434 | 434 | 434 |
