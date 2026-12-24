# Splash baseline for Qwen4-35B-A3B on Apple M5 Pro

Measured on 24 December 2026 for [issue #42](https://github.com/ddonofrio/lwie/issues/42). Splash 1.9.1 ran with the maintainer's launch settings on a Mac mini with Apple M5 Pro and 24 GiB. The [investigation](../../../.agents/investigations/qwen4-10.md) holds the experiment record and the plan fixed before the main visits.

## Result

**The number to beat**, series L, 64 visits per prompt:

| Text | Prompt | Median tokens/s | Range |
| --- | --- | ---: | ---: |
| Code | `code` | **112.2** | 102.0–127.3 |
| Code | `code-new` | **113.1** | 101.6–159.0 |
| Prose | `prose` | **101.7** | 95.1–107.5 |
| Prose | `prose-new` | **104.3** | 99.5–111.0 |

Splash's processes peak at 18.11 GB in a short request and at 19.03 GB in a request of 100,000 tokens. System swap stays level.

## Deviations and limits, read first

1. **Every visit ran with the sampler active. Its cost is undetected and bounded.** During the reply the client reads the process footprints ten times a second and Splash's `/status` once a second. Under the baseline's plan, the [sampler check](#sampler) detected no cost, and up to 4.0 tokens/s (3.3%) stays compatible with it. An earlier check with a smaller expert store found 2.4 tokens/s less, 95% interval 0.6 to 4.3. The figures here are published as measured. Measure LWIE with the same client and the same sampler.
2. **The run count is 64, below what the formula asks.** The pilot's spread gave n = 119 to 8,607 per prompt and series. The ticket caps n at 64 until the instrument improves. The coordinating session decided on 24 December 2026 to stop at 64, before the main visits ran.
3. **The noise budget of 0.4 tokens/s is missed.** The 95% intervals reach ±1.0 to ±1.6 tokens/s for three prompts of series L and ±4.6 for `code-new`. The [noise section](#noise) gives each one.
4. **None of the improvements that the ticket names has a demonstrated benefit here:**
   - *Longer replies.* A reply twice as long takes as long as two replies and is worth about two of them while its parts vary independently. Split by characters, the times of the two halves correlate between −0.50 and 0.26 in seven of the eight cells and at 0.83 in `L code-new`, where a longer reply helps least. The negative values, in prose above all, leave room for some saving. Joining recorded replies in pairs [shows no gain](#noise). Real replies of 2,048 tokens remain unmeasured.
   - *Series G only.* Its spread exceeds that of series L in three of four prompts. All 64 texts of each prompt differ at temperature 0.
   - *A quieter machine.* The Mac ran no other job, on mains power, with no thermal warning and level swap. Activity Monitor and the Claude app stayed open. The rate correlates with the tokens per cycle at 0.63 to 0.97, and those follow the text.
5. **The mean of `L code-new` cannot resolve 2 tokens/s.** It mixes replies with and without reasoning, which run at different speeds.
6. **The plan matches the expected one** in version, commit, context and expert store. One value differs: `context_bounds.disk` read 805,248 tokens in place of 1,048,576, because the disk had 18 GiB free. The active bound is still the requested 131,072.
7. **The plan depends on free disk.** All nine baseline processes had at least 18.2 GiB free and planned 6,614 expert slots. Below about 14.2 GiB the same launch [plans 5,637](#free-disk-and-the-expert-store) and runs slower. Check the slot count before every comparison.
8. **The display slept during 13 of the 512 visits.** Eight ran above the median of their cell and five below. One is the fastest visit of G `code`. All of them count.

## Identities

| Item | Value |
| --- | --- |
| Splash | 1.9.1, commit `4250b8664936b2cfb21d556bea517c9dfe1961a8`, clean |
| Machine | Mac mini `Mac17,16`, Apple M5 Pro, 24 GiB, macOS 27.2.1 (26B131), mains power, `powermode` 2 |
| Before the first start | 86% of memory free, 280.69 MB of swap used, no thermal or performance warning |
| Plan | 6,614 of 10,240 expert slots, context 131,072 with bound `asked`, budget 19,352,518,656 bytes, int8 K/V cache |

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `mmproj-F16.gguf` | 899,283,200 | `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6` |
| `models/draft/model.safetensors` | 790,326,352 | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |
| `serve.sh` | 1,168 | `d55ad327b838806cd47899b9cf310e3064a519304f25a828bca05bd24b35670f` |

## Commands

`serve.sh` ran unchanged with `VISION`, `CONTEXT`, `DRAFT` and `SPLASH_PORT` unset. The [client](../../tools/splash.py) sends one streamed request at a time with a fresh `cache_salt`. Every response reported zero cached prompt tokens. Run it from the repository root, with `E` naming the evidence folder.

```sh
PYTHONPATH=benchmarks python3 -B -m tools.splash run $E/main.jsonl --prompts $E/prompts.json --process main-1 --rounds 16
PYTHONPATH=benchmarks python3 -B -m tools.splash run $E/depth.jsonl --prompts $E/prompts.json --process depth-1 --cells G:code,D:code-32k,D:code-100k --rounds 1 --no-rotate
PYTHONPATH=benchmarks python3 -B -m tools.splash summary $E/main.jsonl
```

The first command ran once in each of four fresh processes, `main-1` to `main-4`. The second ran once in each of three, `depth-1` to `depth-3`. Each process began with one warm-up visit, which is kept and left out of the figures.

| Series | Settings | Output |
| --- | --- | --- |
| L | Launch defaults: temperature 1.0, top_p 0.95, top_k 20, reasoning high | 1,024 tokens |
| G | L with temperature 0 | 1,024 tokens |
| D | G after 32,000 or 100,000 input tokens of code | 1,024 tokens |

## Speed

Each cell gives the median and, in parentheses, the range over 64 visits. The rate divides N − 1 tokens by the time from the first to the last emission. The server's own `predicted_per_second` divides the same N − 1 by its own decode time and gives the same medians within 0.01 tokens/s. Accepted share is accepted over drafted tokens. Tokens per cycle count every token a verification cycle delivers.

| Series and prompt | Tokens/s | Accepted share, % | Tokens per cycle | ms per cycle | First token, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| L `code` | 112.20 (101.96–127.25) | 59.1 (47.0–75.3) | 3.08 (2.74–3.77) | 27.3 (25.8–30.8) | 0.572 (0.370–0.661) |
| L `code-new` | 113.10 (101.55–158.98) | 66.5 (56.7–85.6) | 3.35 (2.98–5.40) | 30.2 (26.9–34.0) | 0.526 (0.490–0.659) |
| L `prose` | 101.72 (95.07–107.53) | 39.0 (33.5–43.4) | 2.47 (2.32–2.60) | 24.2 (23.3–25.6) | 0.544 (0.489–0.644) |
| L `prose-new` | 104.27 (99.49–110.96) | 48.1 (42.0–54.0) | 2.66 (2.47–2.90) | 25.4 (23.9–26.8) | 0.575 (0.498–0.702) |
| G `code` | 123.32 (106.06–134.75) | 54.7 (39.3–63.5) | 2.97 (2.61–3.35) | 23.9 (22.7–29.6) | 0.415 (0.343–0.631) |
| G `code-new` | 125.12 (114.81–146.97) | 67.9 (52.0–79.0) | 3.34 (2.79–4.43) | 26.9 (23.7–31.1) | 0.451 (0.347–0.630) |
| G `prose` | 115.52 (105.23–121.42) | 29.1 (24.7–33.7) | 2.48 (2.35–2.60) | 21.4 (20.9–22.5) | 0.290 (0.238–0.644) |
| G `prose-new` | 120.82 (112.28–131.59) | 40.3 (31.7–47.0) | 2.70 (2.52–2.92) | 22.2 (21.3–23.9) | 0.332 (0.257–0.665) |

**Bound on the rate.** The rate is exact when every token arrives as its own piece. If the first piece held k tokens, it would read high by (k − 1)/1,023, in Splash's favour: about 0.2% for k = 3. Splash sends one piece per token, also when a cycle delivers several, so this bias is absent from most visits. The number of pieces equals the number of tokens in 428 of the 512 visits. 68 hold one piece fewer and 16 hold two to five fewer. Even if all the missing tokens belonged to the first or last piece, the rate would read high by at most 0.1% in the former and 0.6% in the latter, the highest value being in the reply of 364 tokens.

**Replies without reasoning in `L code-new`.** Four of 64 visits (6%) skipped the reasoning.

| Kind | Visits | Median tokens/s | Range |
| --- | ---: | ---: | ---: |
| With reasoning | 60 | 112.51 | 101.55–151.52 |
| Without reasoning | 4 | 154.06 | 122.04–158.98 |

Three replies of series L ended before 1,024 tokens and count like the others: `code-new` at 914 and 364 tokens, `prose-new` at 979.

### After a long prompt

Series D has three visits per length, one in each of three processes. Its short row is the `code` prompt in the same processes.

| Input tokens | Tokens/s | Tokens per cycle | ms per cycle | First token, s | Prompt tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 49 | 128.2 (123.1–129.0) | 3.04 (2.94–3.09) | 23.9 (23.5–24.1) | 0.42 (0.36–0.45) | — |
| 32,000 | 135.5 (131.5–138.2) | 3.69 (3.67–3.93) | 28.1 (27.1–28.5) | 12.56 (12.31–13.53) | 2,553 (2,370–2,605) |
| 100,000 | 120.6 (119.0–122.3) | 3.55 (3.44–3.59) | 29.3 (28.9–29.5) | 40.82 (40.56–43.77) | 2,453 (2,288–2,469) |

The long prompts are LWIE source code followed by a question about it. Their text differs from the short prompt, so the rows compare whole requests and leave the cost of depth alone unmeasured.

## Memory

Peak over the visit in GB of 10⁹ bytes, as median and range over the three `depth` processes.

| Candidate figure | Short request | 32,000 tokens | 100,000 tokens |
| --- | ---: | ---: | ---: |
| (a) Physical footprint of all Splash processes | 18.11 (18.01–18.23) | 18.28 (18.22–18.59) | 19.03 (18.96–19.22) |
| (b) Metal bytes, highest sampled `memory_actual.current_bytes` | 16.83 (16.81–16.83) | 17.17 | 17.90 |
| (c) Change in system swap | 0 | 0 | 0 |
| Budget that Splash prints at start | 19.35 | 19.35 | 19.35 |

Row (b) is the highest `current_bytes` among the `/status` samples of the visit. `peak_bytes`, the peak over the life of the process, gives the same value in every visit of the table except one: the short request of `depth-3`, 16.81 against 16.83 GB. The medians are equal.

The native engine alone holds 17.43, 17.79 and 18.52 GB of (a). The Python server holds the rest, 0.3 to 0.8 GB, and gives part of it back with use: later short requests of the main visits peak near 17.75 GB. The K/V cache accounts for the growth with length: 0.10, 0.46 and 1.18 GB allocated. Swap went from 280.69 MB before the main visits to 254.94 MB after them.

**The ceiling the project works with is option A of the ticket:** Splash's process footprint at the 100,000-token request plus 1 GB, which is 19.03 + 1 = **20.03 GB**, provided system swap does not grow. The 19.03 GB is the median of three processes. The lowest read 18.96 GB, so the ceiling lies 1.07 GB above that one. Diego was asked, did not pick an option, and answered that the documentation already settles it. Option A is the project's reading of the documented allowance of up to 1 GB above the competitor, and the ticket's own suggestion. The coordinating session relayed that answer on 24 December 2026.

## Noise

Each median has two 95% intervals that respect the four processes: a bootstrap over processes and then visits, and Student's t with three degrees of freedom over the process medians. The table shows the wider one. The last two columns are true differences between two engines, if LWIE is measured the same way and proves equally noisy.

| Series and prompt | SD | Medians of the four processes | 95% interval | Half-width | Detected at even odds | Detected at 80% |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| L `code` | 4.97 | 111.5, 112.8, 110.5, 112.2 | 110.2–113.3 | 1.6 | 2.2 | 2.9 |
| L `code-new` | 13.59 | 118.3, 112.4, 112.8, 112.3 | 109.3–118.5 | 4.6 | 6.5 | 8.5 |
| L `prose` | 2.57 | 102.6, 101.8, 101.6, 101.0 | 100.8–102.9 | 1.1 | 1.5 | 2.0 |
| L `prose-new` | 2.60 | 104.2, 104.9, 103.9, 105.2 | 103.6–105.6 | 1.0 | 1.4 | 1.8 |
| G `code` | 5.41 | 122.9, 124.2, 121.0, 123.7 | 120.7–125.2 | 2.2 | 3.2 | 4.1 |
| G `code-new` | 6.66 | 124.2, 127.8, 123.1, 125.9 | 121.9–128.5 | 3.3 | 4.6 | 6.0 |
| G `prose` | 3.97 | 114.7, 116.1, 115.1, 116.2 | 114.1–117.1 | 1.5 | 2.1 | 2.8 |
| G `prose-new` | 3.61 | 118.9, 123.2, 121.1, 120.6 | 118.1–123.8 | 2.8 | 4.0 | 5.2 |

**How the last two columns are made.** The first is the half-width times √2, the half-width of the interval of a difference. A true difference of that size is detected about half the time: 54% in a simulation. The simulation draws four normal process medians per engine, 20,000 times, and calls a difference detected when it exceeds 3.18 standard errors, the t criterion of the intervals. Detection reaches 80% at 1.3 times that size, which gives the last column. The two bootstrap rows, L `prose` and G `prose`, use the same factor as an approximation. A plain normal estimate gives a factor of 1.4.

**What 64 visits can resolve.** A true difference of 2 tokens/s is detected about four times in five on the two prose prompts of series L. On L `code` it takes 2.9 and on L `code-new` 8.5. Compare LWIE and Splash in interleaved processes.

**Longer replies, inferred from the recorded data.** Consecutive replies of the same process and prompt were joined into 32 replies of about 2,048 tokens, which take the same time to measure. Their standard deviation is 0.58 to 0.81 of the single one, near the 0.71 of independent halves. The 95% half-width grows in five of eight cells, stays in one (L `prose-new`) and shrinks in two (G `code-new` from 3.3 to 2.4 and G `prose-new` from 2.8 to 2.4). Joining shows no consistent gain. It joins separate replies, so it cannot show how a single longer reply behaves.

### Second target: time per cycle

The rate is tokens per cycle over time per cycle. The second factor stands beside the rate as its own target, because it separates a faster cycle from a better draft. These figures come from the same recorded visits, with the intervals and the simulation above.

| Series and prompt | Median ms per cycle | SD | Half-width | Detected at even odds | Same, for the rate | Detected at 80%, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L `code` | 27.33 | 1.03 | 0.28 | 0.40 ms, 1.4% | 2.0% | 0.5 |
| L `code-new` | 30.24 | 1.75 | 1.95 | 2.76 ms, 9.1% | 5.8% | 3.6 |
| L `prose` | 24.16 | 0.53 | 0.20 | 0.28 ms, 1.2% | 1.5% | 0.4 |
| L `prose-new` | 25.45 | 0.59 | 0.38 | 0.54 ms, 2.1% | 1.4% | 0.7 |
| G `code` | 23.86 | 0.96 | 0.43 | 0.61 ms, 2.6% | 2.6% | 0.8 |
| G `code-new` | 26.86 | 1.65 | 0.54 | 0.76 ms, 2.8% | 3.7% | 1.0 |
| G `prose` | 21.45 | 0.38 | 0.24 | 0.34 ms, 1.6% | 1.8% | 0.4 |
| G `prose-new` | 22.21 | 0.45 | 0.21 | 0.30 ms, 1.3% | 3.3% | 0.4 |

As a share of its median, time per cycle resolves a smaller difference than the rate in five cells, an equal one in G `code` and a larger one in L `code-new` and L `prose-new`. The gain is modest in most cells. Time per cycle depends on the rows verified per cycle, and so on the text and the draft. Compare it on the same prompts with tokens per cycle beside it. An engine that verifies more rows can have slower cycles and a higher rate.

### Sampler

Two checks of 24 December 2026 ran G `code`, each in one fresh process: a warm-up, then 32 visits with the sampler and 32 without, in the order on, off, off, on. Both [plans](../../../.agents/investigations/qwen4-10.md#plan-for-the-sampler-check-fixed-before-it-runs) were fixed first. The first process planned 5,637 expert slots because the disk was nearly full. **The repeat had the baseline's 6,614 slots and is the one that applies to the baseline.** The runs are kept apart and are not pooled.

**Repeat, 6,614 slots.**

| Quantity | Median, sampler on | Median, off | Mean difference, on − off | 95% interval | Detected at even odds | Detected at 80% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tokens/s | 123.20 | 124.46 | −0.89 | −3.97 to +2.19 | 3.1 | 4.3 |
| ms per cycle | 23.55 | 23.64 | −0.07 | −0.37 to +0.23 | 0.3 | 0.4 |
| First token, ms | 412 | 394 | +25 | −11 to +61 | 36 | 50 |
| Tokens per cycle | 2.91 | 2.94 | −0.03 | −0.13 to +0.07 | 0.10 | 0.14 |

**First check, 5,637 slots.**

| Quantity | Median, sampler on | Median, off | Mean difference, on − off | 95% interval | Detected at even odds | Detected at 80% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tokens/s | 104.90 | 106.92 | −2.45 | −4.31 to −0.58 | 1.9 | 2.6 |
| ms per cycle | 27.35 | 27.40 | +0.11 | −0.48 to +0.70 | 0.6 | 0.8 |
| First token, ms | 597 | 572 | +29 | +10 to +48 | 19 | 27 |
| Tokens per cycle | 2.87 | 2.94 | −0.06 | −0.15 to +0.03 | 0.09 | 0.13 |

The interval is Student's t over the 16 blocks of four visits. A bootstrap over blocks of the difference of medians gives −3.4 to +2.0 tokens/s in the repeat and −4.1 to −0.3 in the first check. The last column is 1.4 times the one before it, from a simulation with 16 blocks.

**Reading.** By the rule fixed before the runs, the repeat detects no cost: the intervals of the rate and of the time per cycle both include zero. The largest costs compatible with it are 4.0 tokens/s (3.3%) and 0.23 ms per cycle (1.0%). The first check found a cost in the rate and none in the time per cycle. The two agree with each other, because the repeat's wider interval contains the first estimate of −2.45. A small cost therefore remains possible. The time per cycle, the primary quantity, shows none in either run.

**What it means for the number to beat.** Without the sampler the repeat ran 0.8% faster, with an interval from 1.7% slower to 3.3% faster. If the same share held for the other cells, which is an assumption, the 112.2 tokens/s of L `code` would move by +0.9 (−1.9 to +3.7) and the 101.7 of L `prose` by +0.8 (−1.7 to +3.4). The data give no ground for a correction, and the published figures stay as measured. Running LWIE with the same client and sampler keeps that uncertainty out of the comparison as far as the sampler costs both engines the same.

**The repeat reproduces the baseline.** Its sampled visits have a median of 123.20 tokens/s and 23.55 ms per cycle. The 64 baseline visits of G `code` have 123.32 and 23.86.

| Condition | First check | Repeat |
| --- | --- | --- |
| Free disk before the start | 11.0 GiB | 49 GiB |
| Load average over one minute | 1.7 | 1.8 |
| System swap, constant in every reading | 554.50 MB | 581.62 MB |
| macOS pressure | Normal | Normal |
| Visits after which Splash reported `warning` | 41 of 64 | 62 of 64 |
| Errors, cached tokens, thermal warnings | 0 | 0 |

Chrome Remote Desktop used a median of 14% of one core in the first check (8% to 22%) and 5% in the repeat (3% to 19%).

The recorded baseline visits agree that single reads are cheap. The gap between bursts of tokens in which a `/status` read ends is 1.31 ms longer than the others (standard error 0.09), and shifting the sample times by 333 ms gives the same excess, 1.35 ms (0.10), because a long gap is more likely to contain any instant. This is inferred and cannot show a steady cost.

### Free disk and the expert store

Splash keeps 10 GiB of the volume free and gives its automatic SSD cache a quarter of what lies above. The cache needs two state slots and 1 GiB, 1,115,160,576 bytes here (`runtime/engine/RuntimeResources.mm:233`, `runtime/engine/DiskSpace.cpp:74`). With less, it stays off. K/V can then no longer spill, and the expert store starts at 85% of its slots with the rest held back.

| | Nine baseline processes | First sampler check | Repeat |
| --- | ---: | ---: | ---: |
| Free disk when Splash started | 18.3 to 18.5 GiB | 11.0 GiB | 49.1 GiB |
| SSD cache | On, up to 2.1 GiB | Off | On, up to 9.8 GiB |
| Expert slots | 6,614 | 5,637 | 6,614 |
| `target_weights_bytes` | 14,164,256,016 | 12,499,510,544 | 14,164,256,016 |
| `host_held_back_bytes` | 0 | 1,695,416,320 | 0 |

The 977 missing slots of 1,703,936 bytes are exactly the difference in `target_weights_bytes`. The command line, `serve.sh`, the budget, the recommended working set and the GPU limit are equal. The store never grew back during the 65 visits of the first check.

**The repeat tested the explanation.** The rule read from the source predicted that the same launch with room on the disk would plan 6,614 slots again. It did, before the first visit. G `code` then ran at 123.2 tokens/s in place of 104.9, sampler on in both. That is one process per state, two hours apart, so the size of the slowdown is indicative.

By the source, the least free disk for this launch is 10 GiB + 4 × 1,115,160,576 = 15,198,060,544 bytes, or 14.15 GiB. This is a derivation, and no run at that limit has tested it.

**Pilot.** Two processes of 8 visits per prompt and series ran before the plan was fixed. Seven of its eight medians lie below those of the main visits, by 0.6 to 3.4 tokens/s. Three pilot medians fall outside the intervals above: L `code` at 108.8, L `prose-new` at 106.1 and G `prose` at 113.3. Conditions between sessions can therefore move a median by more than its interval, which is a further reason to interleave.

## Evidence

The raw data stay on the maintainer's Mac in `/Users/diego/code/lwie/.build/qwen4-baseline-evidence`.

| Path | Content |
| --- | --- |
| `main.jsonl`, `main.log` | 512 main visits and 4 warm-ups |
| `depth.jsonl` | Series D with its short requests |
| `pilot-1.jsonl`, `pilot-2.jsonl`, `verify.jsonl` | Pilot and first verification visit |
| `sampler.jsonl`, `sampler-1/` | First sampler check, 64 visits and a warm-up, with 5,637 expert slots |
| `sampler-2.jsonl`, `sampler-2/` | Repeat of the sampler check, 64 visits and a warm-up, with 6,614 expert slots |
| `issue-49/visits.jsonl` | Four long replies of 12,000 tokens for [issue #49](https://github.com/ddonofrio/lwie/issues/49), kept out of every figure here |
| `prompts.json`, `prompts/` | Frozen prompts with token counts and digests |
| `main-1/` and the other process folders | Server log, command lines, first `/status` and host state |
| `analysis.py`, `analysis_memory.py`, `analysis_review.py`, `analysis_sampler.py`, `analysis_sampler_2.py` | Scripts behind the intervals, the memory table, the time per cycle, joined replies and detection, and the two sampler checks |

Each line of a `.jsonl` file is one visit. `request_body` holds the exact request, `text` the raw answer, `reasoning` the raw reasoning and `emissions` the time and length of each piece. `before` and `after` hold the full `/status` and the host state. `usage`, `timings`, `metrics` and `finish` come from the response. A warm-up has `"round": "warm-up"`. The client now adds `sampler`, true or false. The baseline visits predate the field and all ran with it.

`verify.jsonl` and all 65 visits of `pilot-1.jsonl` were recorded before `request_body` existed. Their requests can be rebuilt from the saved salt, prompt, series and limit. The stream carries no token IDs, so the replies are kept as text.
