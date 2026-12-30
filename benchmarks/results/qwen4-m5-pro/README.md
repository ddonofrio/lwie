# LWIE and Splash on Qwen4-35B-A3B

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

**The version fails the acceptance.**

| Goal | Result | What decided it |
| --- | --- | --- |
| Speed | **passes** | `code`: LWIE higher, +53.9 (+51.5 to +56.6) tokens/s<br>`code-new`: LWIE higher, +64.9 (+61.3 to +71.1) tokens/s<br>`prose`: LWIE higher, +33.9 (+31.8 to +35.2) tokens/s<br>`prose-new`: LWIE higher, +40.4 (+38.6 to +43.4) tokens/s |
| Fidelity | **passes** | replay 1: 95.73% same first choice, 96.19% overlap<br>replay 2: 95.75% same first choice, 96.12% overlap<br>replay 3: 95.56% same first choice, 96.05% overlap<br>replay 4: 95.92% same first choice, 96.25% overlap<br>prompt pass: 95.61% same first choice, 96.11% overlap |
| Memory | **fails** | Short: highest of 1042 visits 19.27 GB<br>4,000 tokens: highest of 16 visits 19.37 GB<br>32,000 tokens: highest of 8 visits 19.28 GB<br>100,000 tokens: highest of 8 visits 19.25 GB<br>129,000 tokens: highest of 8 visits 19.25 GB<br>swap, LWIE: grew in 18 of 41 processes, at most +125.9 MiB over the state before the start<br>swap, Splash: grew in 1 of 57 processes, at most +191.3 MiB over the state before the start. It decides nothing |

The series is sized to show a lead of this many tokens/s: 4 on `code`, 6 on `code-new`, 4 on `prose`, 4 on `prose-new`. A smaller true lead can print as "no difference shown", which does not mean that LWIE is not faster.

**LWIE has one figure here.** This acceptance and every table take LWIE without the file of expert uses, so its processes start knowing nothing of earlier replies, as Splash's do. A second figure, with the file, was planned and has not run.

## How to read the figures

A cell gives the median over the visits, their range in parentheses and their number. A difference is the median of LWIE less that of Splash, with a 95% interval in parentheses.
The interval holds that of a bootstrap over processes and then visits, and that of Student's t over the medians of the processes. Each process of LWIE is paired with its neighbor of Splash, and both methods follow the differences of the pairs. In `depth` the two share their place in the order and the length of the text, to three tokens, and not the text. "What it shows" names an engine only if the interval leaves zero out. Everything else is "no difference shown", whatever the medians say.

## Generation rate

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| L `code` | 164.2 (145.9–198.0), 192 | 110.3 (100.6–130.8), 192 | +53.9 (+51.5 to +56.6), +48.8% | LWIE higher |
| L `code-new` | 177.7 (148.9–250.3), 192 | 112.8 (101.2–155.7), 192 | +64.9 (+61.3 to +71.1), +57.6% | LWIE higher |
| L `prose` | 135.4 (127.4–146.4), 64 | 101.5 (95.9–110.1), 64 | +33.9 (+31.8 to +35.2), +33.4% | LWIE higher |
| L `prose-new` | 144.8 (136.5–154.0), 64 | 104.4 (96.5–111.8), 64 | +40.4 (+38.6 to +43.4), +38.7% | LWIE higher |
| G `code` | 167.8 (153.0–198.8), 64 | 121.9 (107.8–134.2), 64 | +45.9 (+42.0 to +49.9), +37.6% | LWIE higher |
| G `code-new` | 196.3 (172.3–223.0), 64 | 123.9 (109.9–145.1), 64 | +72.5 (+69.4 to +75.9), +58.5% | LWIE higher |
| G `prose` | 136.5 (129.3–142.9), 64 | 114.1 (107.5–120.0), 64 | +22.3 (+20.3 to +24.6), +19.6% | LWIE higher |
| G `prose-new` | 150.6 (140.9–161.0), 64 | 118.4 (107.8–128.5), 64 | +32.3 (+29.7 to +34.9), +27.3% | LWIE higher |

The rate divides N − 1 tokens by the time from the first to the last emission, at the client, for both engines.

### Visits for each prompt

The rule was fixed before the series: a prompt whose interval of the difference is wider than wanted gets another block of processes, at most 4. It reads the width alone and never which engine is ahead. The width is set so that a true lead of the size given is shown at least four times in five. A smaller lead can stay unseen.

| Series and prompt | LWIE | Splash | Half the interval now, tokens/s | Wanted | Smallest lead to show, tokens/s | Why this number |
| --- | --- | --- | --- | --- | --- | --- |
| L `code` | 192 | 192 | ±2.55 | ±2.50 | 4 | The interval was ±3.53, then ±3.56, then ±2.96, then ±2.94 after the visits so far, so 4 of at most 4 blocks were added. **It is still too wide at the limit** |
| L `code-new` | 192 | 192 | ±4.91 | ±3.50 | 6 | The interval was ±6.92, then ±5.99, then ±5.82, then ±5.61 after the visits so far, so 4 of at most 4 blocks were added. **It is still too wide at the limit** |
| L `prose` | 64 | 64 | ±1.72 | ±2.50 | 4 | The planned 64. The interval was narrow enough |
| L `prose-new` | 64 | 64 | ±2.37 | ±2.50 | 4 | The planned 64. The interval was narrow enough |

### Noise

| Series and prompt | Engine | Medians of the processes, in order | 95% interval |
| --- | --- | --- | --- |
| L `code` | LWIE | 167.1, 162.2, 164.6, 164.4, 164.3, 167.5, 169.3, 166.5, 166.1, 161.4, 160.0, 163.9, 162.5, 165.1, 163.7, 163.5, 169.7, 161.3, 161.1, 160.4, 163.1, 166.6, 166.2, 158.0 | 162.9–166.3 |
| L `code` | Splash | 107.6, 113.5, 110.2, 109.7, 108.7, 108.9, 111.5, 108.8, 111.6, 111.4, 116.4, 109.1, 112.3, 109.1, 109.8, 115.9, 107.7, 111.1, 109.8, 111.0, 111.8, 110.0, 111.2, 111.2 | 109.3–111.5 |
| L `code-new` | LWIE | 175.5, 187.6, 184.2, 172.2, 173.2, 171.1, 172.3, 182.9, 174.0, 181.2, 183.6, 186.1, 177.1, 171.1, 189.0, 171.7, 174.1, 183.9, 181.9, 173.3, 171.2, 185.3, 178.8, 179.5 | 174.2–183.9 |
| L `code-new` | Splash | 108.3, 112.9, 110.6, 110.6, 110.8, 113.7, 117.6, 114.4, 114.0, 112.8, 112.1, 114.4, 110.4, 113.6, 115.0, 114.3, 113.4, 112.8, 110.6, 110.3, 111.4, 111.0, 113.1, 113.2 | 111.1–113.8 |
| L `prose` | LWIE | 136.4, 134.7, 134.4, 133.7, 133.5, 136.1, 133.7, 137.3 | 133.6–136.4 |
| L `prose` | Splash | 101.1, 102.1, 101.0, 100.7, 101.2, 101.8, 102.1, 101.9 | 100.4–102.6 |
| L `prose-new` | LWIE | 148.0, 145.4, 148.0, 144.7, 143.7, 144.1, 147.1, 143.6 | 143.7–147.3 |
| L `prose-new` | Splash | 103.3, 106.4, 103.6, 104.7, 104.3, 105.3, 104.4, 105.0 | 103.4–105.4 |
| G `code` | LWIE | 162.3, 172.0, 165.4, 166.2, 168.8, 168.2, 176.0, 168.8 | 164.2–171.4 |
| G `code` | Splash | 121.6, 120.7, 121.8, 121.1, 123.0, 122.7, 123.1, 122.4 | 120.7–123.3 |
| G `code-new` | LWIE | 196.6, 198.6, 195.5, 193.9, 196.5, 197.4, 193.6, 196.9 | 194.7–197.5 |
| G `code-new` | Splash | 117.6, 124.9, 125.2, 124.8, 126.4, 119.5, 122.1, 127.0 | 120.6–126.3 |
| G `prose` | LWIE | 135.7, 136.9, 136.2, 138.3, 137.3, 138.2, 136.1, 136.0 | 135.7–138.2 |
| G `prose` | Splash | 114.9, 115.7, 113.6, 112.9, 113.7, 113.3, 116.3, 115.7 | 113.5–115.8 |
| G `prose-new` | LWIE | 149.6, 153.5, 150.1, 148.6, 150.7, 155.1, 150.7, 151.6 | 149.2–153.2 |
| G `prose-new` | Splash | 118.3, 117.0, 121.8, 119.4, 118.5, 120.7, 118.7, 116.8 | 117.2–120.3 |

## Cycles

**Tokens per cycle**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| L `code` | 2.93 (2.58–3.67), 192 | 2.48 (2.21–3.01), 192 | +0.45 (+0.39 to +0.50), +18.1% | LWIE higher |
| L `code-new` | 3.23 (2.62–5.25), 192 | 2.78 (2.36–4.83), 192 | +0.45 (+0.37 to +0.58), +16.2% | LWIE higher |
| L `prose` | 2.30 (2.19–2.51), 64 | 2.08 (1.93–2.31), 64 | +0.22 (+0.19 to +0.25), +10.7% | LWIE higher |
| L `prose-new` | 2.53 (2.40–2.74), 64 | 2.21 (2.06–2.42), 64 | +0.32 (+0.28 to +0.38), +14.6% | LWIE higher |
| G `code` | 3.15 (2.84–3.76), 64 | 2.87 (2.66–3.23), 64 | +0.28 (+0.21 to +0.38), +9.8% | LWIE higher |
| G `code-new` | 3.60 (3.18–4.32), 64 | 3.13 (2.71–4.19), 64 | +0.47 (+0.35 to +0.59), +15.0% | LWIE higher |
| G `prose` | 2.42 (2.29–2.53), 64 | 2.45 (2.33–2.58), 64 | -0.03 (-0.06 to +0.02), -1.1% | no difference shown |
| G `prose-new` | 2.77 (2.62–3.01), 64 | 2.66 (2.50–2.87), 64 | +0.11 (+0.07 to +0.16), +4.2% | LWIE higher |

**ms per cycle**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| L `code` | 17.85 (17.27–18.55), 192 | 22.50 (21.53–25.73), 192 | -4.64 (-4.79 to -4.52), -20.6% | LWIE faster |
| L `code-new` | 18.15 (17.56–21.60), 192 | 24.81 (22.30–31.68), 192 | -6.67 (-6.98 to -6.24), -26.9% | LWIE faster |
| L `prose` | 17.03 (16.51–17.48), 64 | 20.48 (20.02–22.85), 64 | -3.45 (-3.57 to -3.27), -16.8% | LWIE faster |
| L `prose-new` | 17.51 (16.91–18.72), 64 | 21.20 (20.66–22.56), 64 | -3.70 (-3.87 to -3.59), -17.4% | LWIE faster |
| G `code` | 18.67 (18.22–19.32), 64 | 23.26 (22.40–28.42), 64 | -4.59 (-4.76 to -4.37), -19.7% | LWIE faster |
| G `code-new` | 18.45 (18.20–19.42), 64 | 25.55 (23.20–28.89), 64 | -7.10 (-7.54 to -6.64), -27.8% | LWIE faster |
| G `prose` | 17.69 (17.39–18.00), 64 | 21.30 (20.72–22.70), 64 | -3.61 (-3.75 to -3.50), -16.9% | LWIE faster |
| G `prose-new` | 18.27 (17.76–20.11), 64 | 22.35 (21.46–24.91), 64 | -4.08 (-4.27 to -3.79), -18.3% | LWIE faster |

A cycle is every pass of the target, also one that checks no guess: the change of `scheduler.decode_batches` in Splash and `speculation.cycles` in LWIE.

## Latency

**First token, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| L `code` | 0.139 (0.121–0.218), 192 | 0.549 (0.359–0.699), 192 | -0.411 (-0.420 to -0.402), -74.8% | LWIE faster |
| L `code-new` | 0.129 (0.121–0.200), 192 | 0.519 (0.478–0.712), 192 | -0.390 (-0.400 to -0.383), -75.1% | LWIE faster |
| L `prose` | 0.133 (0.119–0.294), 64 | 0.536 (0.452–0.621), 64 | -0.403 (-0.423 to -0.359), -75.3% | LWIE faster |
| L `prose-new` | 0.154 (0.133–0.224), 64 | 0.556 (0.487–0.858), 64 | -0.403 (-0.432 to -0.384), -72.4% | LWIE faster |
| G `code` | 0.126 (0.118–0.197), 64 | 0.406 (0.326–0.623), 64 | -0.280 (-0.309 to -0.249), -68.9% | LWIE faster |
| G `code-new` | 0.128 (0.115–0.207), 64 | 0.426 (0.317–0.594), 64 | -0.298 (-0.320 to -0.255), -69.9% | LWIE faster |
| G `prose` | 0.121 (0.110–0.193), 64 | 0.271 (0.235–0.621), 64 | -0.150 (-0.186 to -0.133), -55.3% | LWIE faster |
| G `prose-new` | 0.125 (0.119–0.275), 64 | 0.307 (0.252–0.639), 64 | -0.181 (-0.221 to -0.152), -59.2% | LWIE faster |

**Request, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| L `code` | 6.38 (5.30–7.16), 192 | 9.84 (8.38–10.73), 192 | -3.46 (-3.59 to -3.31), -35.2% | LWIE faster |
| L `code-new` | 5.89 (4.22–6.99), 192 | 9.63 (7.17–10.61), 192 | -3.73 (-3.94 to -3.57), -38.8% | LWIE faster |
| L `prose` | 7.74 (7.11–8.20), 64 | 10.63 (9.83–11.18), 64 | -2.90 (-3.04 to -2.73), -27.2% | LWIE faster |
| L `prose-new` | 7.22 (6.79–7.68), 64 | 10.38 (9.04–11.12), 64 | -3.16 (-3.30 to -3.00), -30.5% | LWIE faster |
| G `code` | 6.23 (5.27–6.81), 64 | 8.83 (7.99–9.84), 64 | -2.60 (-2.76 to -2.44), -29.4% | LWIE faster |
| G `code-new` | 5.34 (4.72–6.07), 64 | 8.66 (7.44–9.81), 64 | -3.31 (-3.57 to -3.15), -38.3% | LWIE faster |
| G `prose` | 7.62 (7.29–8.03), 64 | 9.24 (8.80–10.03), 64 | -1.63 (-1.76 to -1.49), -17.6% | LWIE faster |
| G `prose-new` | 6.92 (6.50–7.49), 64 | 8.93 (8.26–10.12), 64 | -2.02 (-2.21 to -1.86), -22.6% | LWIE faster |

## Prompts by length

- `code-64`, first token: **LWIE is faster**, 0.123 against 0.561.
- `code-64`, generation rate: **LWIE is faster**, 164.5 against 120.4.
- `code-256`, first token: **LWIE is faster**, 0.215 against 0.660.
- `code-256`, generation rate: **LWIE is faster**, 192.0 against 123.7.
- `code-1k`, first token: **LWIE is faster**, 0.463 against 0.933.
- `code-1k`, generation rate: **LWIE is faster**, 211.3 against 130.0.
- `code-4k`, first token: LWIE's median is not worse, and the visits show no difference, 1.512 against 1.518.
- `code-4k`, generation rate: **LWIE is faster**, 176.2 against 116.7.
- `code-32k`, first token: **LWIE is faster**, 11.360 against 11.862.
- `code-32k`, generation rate: **LWIE is faster**, 150.1 against 112.5.
- `code-100k`, first token: LWIE's median is not worse, and the visits show no difference, 37.124 against 37.204.
- `code-100k`, generation rate: **LWIE is faster**, 136.8 against 110.1.
- `code-129k`, first token: **LWIE is faster**, 48.452 against 49.176.
- `code-129k`, generation rate: **LWIE is faster**, 131.1 against 108.3.

**Tokens/s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| G `code` | 163.4 (154.4–172.6), 16 | 122.6 (108.5–127.1), 16 | +40.7 (+34.8 to +48.0), +33.2% | LWIE higher |
| D `code-64` | 164.5 (154.3–186.4), 16 | 120.4 (113.8–132.3), 16 | +44.2 (+39.3 to +57.8), +36.7% | LWIE higher |
| D `code-256` | 192.0 (160.8–226.4), 16 | 123.7 (109.4–142.3), 16 | +68.3 (+52.7 to +90.0), +55.2% | LWIE higher |
| D `code-1k` | 211.3 (166.9–304.7), 16 | 130.0 (116.5–170.4), 16 | +81.3 (+55.1 to +125.1), +62.5% | LWIE higher |
| D `code-4k` | 176.2 (134.2–311.1), 16 | 116.7 (102.9–156.2), 16 | +59.6 (+33.5 to +84.9), +51.1% | LWIE higher |
| D `code-32k` | 150.1 (142.4–178.1), 8 | 112.5 (101.8–120.4), 8 | +37.7 (+29.5 to +50.1), +33.5% | LWIE higher |
| D `code-100k` | 136.8 (128.2–155.3), 8 | 110.1 (97.3–127.3), 8 | +26.7 (+15.6 to +39.8), +24.2% | LWIE higher |
| D `code-129k` | 131.1 (119.0–150.7), 8 | 108.3 (99.7–117.0), 8 | +22.8 (+13.3 to +34.0), +21.1% | LWIE higher |

**First token, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| G `code` | 0.128 (0.119–0.136), 16 | 0.466 (0.384–0.535), 16 | -0.338 (-0.371 to -0.312), -72.6% | LWIE faster |
| D `code-64` | 0.123 (0.115–0.131), 16 | 0.561 (0.475–0.729), 16 | -0.437 (-0.497 to -0.390), -78.0% | LWIE faster |
| D `code-256` | 0.215 (0.199–0.286), 16 | 0.660 (0.601–0.709), 16 | -0.445 (-0.462 to -0.418), -67.4% | LWIE faster |
| D `code-1k` | 0.463 (0.447–0.478), 16 | 0.933 (0.889–0.993), 16 | -0.470 (-0.489 to -0.445), -50.4% | LWIE faster |
| D `code-4k` | 1.512 (1.461–1.572), 16 | 1.518 (1.472–1.560), 16 | -0.006 (-0.049 to +0.019), -0.4% | no difference shown |
| D `code-32k` | 11.360 (11.280–11.408), 8 | 11.862 (11.693–12.569), 8 | -0.503 (-0.787 to -0.367), -4.2% | LWIE faster |
| D `code-100k` | 37.124 (36.855–37.261), 8 | 37.204 (37.088–37.272), 8 | -0.079 (-0.306 to +0.088), -0.2% | no difference shown |
| D `code-129k` | 48.452 (48.319–48.577), 8 | 49.176 (48.653–49.699), 8 | -0.723 (-1.133 to -0.253), -1.5% | LWIE faster |

**Tokens per cycle**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| G `code` | 3.10 (2.93–3.29), 16 | 2.92 (2.56–3.17), 16 | +0.19 (+0.02 to +0.28), +6.4% | LWIE higher |
| D `code-64` | 3.10 (2.80–3.55), 16 | 2.87 (2.68–3.14), 16 | +0.23 (+0.08 to +0.45), +7.9% | LWIE higher |
| D `code-256` | 3.68 (2.99–4.43), 16 | 3.08 (2.50–4.09), 16 | +0.60 (+0.10 to +1.10), +19.6% | LWIE higher |
| D `code-1k` | 4.11 (3.16–6.64), 16 | 3.45 (2.82–5.59), 16 | +0.66 (-0.52 to +1.67), +19.1% | no difference shown |
| D `code-4k` | 3.59 (2.62–7.69), 16 | 2.99 (2.47–5.38), 16 | +0.60 (-0.32 to +1.35), +20.2% | no difference shown |
| D `code-32k` | 3.06 (2.87–3.92), 8 | 2.92 (2.60–3.13), 8 | +0.14 (-0.07 to +0.59), +4.9% | no difference shown |
| D `code-100k` | 2.88 (2.68–3.48), 8 | 2.98 (2.56–3.37), 8 | -0.10 (-0.44 to +0.29), -3.3% | no difference shown |
| D `code-129k` | 2.88 (2.72–3.38), 8 | 2.78 (2.50–3.76), 8 | +0.09 (-0.38 to +0.43), +3.4% | no difference shown |

**ms per cycle**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| G `code` | 19.00 (18.73–19.30), 16 | 24.23 (22.80–25.92), 16 | -5.23 (-5.88 to -4.66), -21.6% | LWIE faster |
| D `code-64` | 18.66 (18.17–19.27), 16 | 23.81 (22.82–25.76), 16 | -5.15 (-5.86 to -4.71), -21.6% | LWIE faster |
| D `code-256` | 18.92 (18.60–19.98), 16 | 24.53 (22.86–30.50), 16 | -5.60 (-6.98 to -4.82), -22.8% | LWIE faster |
| D `code-1k` | 19.39 (18.82–21.80), 16 | 26.92 (23.92–32.93), 16 | -7.53 (-10.54 to -5.05), -28.0% | LWIE faster |
| D `code-4k` | 20.45 (19.50–24.72), 16 | 25.75 (24.02–35.92), 16 | -5.31 (-7.95 to -3.95), -20.6% | LWIE faster |
| D `code-32k` | 20.43 (20.19–22.01), 8 | 25.40 (25.00–26.81), 8 | -4.96 (-6.13 to -4.11), -19.5% | LWIE faster |
| D `code-100k` | 21.11 (20.76–22.41), 8 | 26.98 (25.59–28.80), 8 | -5.87 (-6.86 to -4.78), -21.8% | LWIE faster |
| D `code-129k` | 21.94 (21.12–23.43), 8 | 26.18 (24.98–32.15), 8 | -4.24 (-6.67 to -2.39), -16.2% | LWIE faster |

**First token of the first long prompt after a load, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| D `code-32k` | 11.387 (11.242–11.469), 8 | 12.664 (12.514–12.784), 8 | -1.278 (-1.368 to -1.216), -10.1% | LWIE faster |

Each process begins with this visit. It is what a user gets on the first long prompt, takes longer than the later ones even at a steady clock, and is in no other table.

**Where LWIE's first token goes, s**

| Prompt | First token | The engine reads the prompt | It makes the state | The rest | Visits |
| --- | --- | --- | --- | --- | --- |
| `code-64` | 0.123 | 0.121 | 0.000 | 0.002 | 16 |
| `code-256` | 0.215 | 0.213 | 0.000 | 0.002 | 16 |
| `code-1k` | 0.463 | 0.460 | 0.000 | 0.002 | 16 |
| `code-4k` | 1.512 | 1.509 | 0.000 | 0.003 | 16 |
| `code-32k` | 11.360 | 11.356 | 0.000 | 0.004 | 8 |
| `code-100k` | 37.124 | 37.117 | 0.000 | 0.007 | 8 |
| `code-129k` | 48.452 | 48.443 | 0.000 | 0.009 | 8 |

A long prompt slower than Splash's does not fail the version. The `code` row is the short prompt in the same processes. LWIE runs without prefix reuse. By default its copies of a long prompt's state take the place of up to 117 experts, so these rows can be a little faster than a user sees. [LWIE as it ships](#lwie-as-it-ships) measures that.

## Memory

| Request | LWIE, GB | Splash, GB | LWIE's highest less the ceiling | LWIE's highest less Splash's highest |
| --- | --- | --- | --- | --- |
| Short | 19.22 (19.22–19.27), 784 | 17.87 (17.74–18.63), 784 | -0.76 | +0.64 |
| 4,000 tokens | 19.24 (19.23–19.37), 16 | 17.89 (17.87–18.06), 16 | -0.66 | +1.31 |
| 32,000 tokens | 19.24 (19.24–19.28), 8 | 18.12 (18.11–18.13), 8 | -0.75 | +1.15 |
| 100,000 tokens | 19.25 (19.25–19.25), 8 | 18.86 (18.85–18.87), 8 | -0.78 | +0.38 |
| 129,000 tokens | 19.25 (19.25–19.25), 8 | 19.30 (19.29–19.32), 8 | -0.78 | -0.07 |

The ceiling is 20.03 GB and holds for the highest visit. Each figure is the median peak of the visits, with the lowest and the highest and their number. The last column decides nothing.

## Fidelity

| Route | Positions | Same first choice | Shared odds | Against the mark |
| --- | --- | --- | --- | --- |
| replay 1 | 4096 | 95.73% | 96.19% | passes |
| replay 2 | 4096 | 95.75% | 96.12% | passes |
| replay 3 | 4096 | 95.56% | 96.05% | passes |
| replay 4 | 4096 | 95.92% | 96.25% | passes |
| plain steps | 4096 | 95.95% | 96.30% | passes |
| prompt pass | 4096 | 95.61% | 96.11% | passes |

The mark is 94.51% of first choices or 95.07% of shared odds, 98% of Splash's agreement with itself. Plain steps are shown for comparison and decide nothing.

**Code and prose apart.** The mark holds for all positions together, and neither kind has one of its own. Agreement on prose is lower than on code for Splash with itself too, so read each beside that line:

| Route | code, first choice | code, shared odds | prose, first choice | prose, shared odds |
| --- | --- | --- | --- | --- |
| Splash with itself | 98.29% | 98.58% | 94.58% | 95.44% |
| replay 1 | 97.46% | 97.96% | 93.99% | 94.43% |
| replay 2 | 97.22% | 97.98% | 94.29% | 94.26% |
| replay 3 | 97.27% | 97.86% | 93.85% | 94.25% |
| replay 4 | 97.22% | 97.97% | 94.63% | 94.52% |
| plain steps | 97.46% | 98.10% | 94.43% | 94.49% |
| prompt pass | 97.66% | 97.99% | 93.55% | 94.24% |

Share of the positions that passes of each number of rows scored:

| Route | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 13 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| replay 1 | 0.5% | 1.7% | 5.8% | 33.2% | 1.4% | 24.6% | 20.1% | 12.7% | 0.0% | 0.2% |
| replay 2 | 0.4% | 2.1% | 6.0% | 31.3% | 1.6% | 28.9% | 20.5% | 9.0% | 0.0% | 0.1% |
| replay 3 | 0.6% | 2.5% | 7.0% | 29.0% | 0.9% | 23.9% | 22.0% | 13.4% | 0.1% | 0.6% |
| replay 4 | 0.3% | 1.7% | 6.8% | 30.6% | 1.4% | 26.6% | 21.4% | 11.1% | 0.0% | 0.0% |
| plain steps | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## LWIE with the file of expert uses

By default LWIE keeps a small file with the experts that earlier replies used, and fills its store by it when it loads. Splash has nothing like it. In this section alone, one arm of LWIE loads such a file. It has seen 4 recorded sessions (`code-1`, `prose-1`, `code-2`, `prose-2`), which answer other prompts than the measured ones, though of the same two kinds, code and prose. Text of another kind gains less. Every process loads its own copy of one frozen file, so no measured reply reaches a later process.

Each process is new and makes one reply to each short prompt with the settings of series L, without a warm-up. Three processes, one of each arm, run one after another and begin with the same prompt.

Not measured.

## Replies that repeat the request

Three requests give a text and ask for it again with a small change: a file of code (`edit`), a longer one (`edit-long`) and prose (`edit-prose`). Reasoning is off. E has temperature 1.0, top-p 0.95, top-k 20 and EG temperature 0. An engine can guess the next tokens from the text of the request here, at almost no cost. Splash does so in every such request, and no option turns it off. How many copied tokens it checks follows from the rows of a cycle, so it also runs with `--verify-rows all`, which always takes the most. Its launch leaves that at `auto`. **These figures stand apart.** They hold for replies that repeat their request and for no others. They are in no other table, and the acceptance does not use them.

Visits to each request: LWIE 16 in 8 processes, Splash as launched 16 in 8 processes, Splash with `--verify-rows all` 16 in 8 processes.

**Tokens/s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| E `edit` | 477.7 (464.2–490.3), 16 | 206.7 (193.5–228.6), 16 | +271.0 (+251.7 to +286.2), +131.1% | LWIE higher |
| E `edit-long` | 467.1 (458.1–474.5), 16 | 195.7 (189.4–200.2), 16 | +271.4 (+266.4 to +275.1), +138.7% | LWIE higher |
| E `edit-prose` | 419.6 (413.5–425.6), 16 | 217.6 (214.2–224.1), 16 | +201.9 (+198.1 to +207.0), +92.8% | LWIE higher |
| EG `edit` | 479.1 (469.5–491.6), 16 | 210.3 (196.9–223.0), 16 | +268.8 (+248.8 to +290.5), +127.8% | LWIE higher |
| EG `edit-long` | 484.0 (482.1–485.3), 16 | 201.5 (199.5–204.6), 16 | +282.5 (+280.8 to +284.2), +140.2% | LWIE higher |
| EG `edit-prose` | 429.2 (428.1–430.1), 16 | 313.0 (305.4–318.6), 16 | +116.3 (+112.9 to +120.1), +37.1% | LWIE higher |

**Tokens per cycle**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| E `edit` | 12.85 (12.45–13.42), 16 | 7.65 (7.55–7.74), 16 | +5.21 (+5.12 to +5.63), +68.1% | LWIE higher |
| E `edit-long` | 13.20 (12.48–13.82), 16 | 7.63 (7.52–7.75), 16 | +5.57 (+5.42 to +5.74), +72.9% | LWIE higher |
| E `edit-prose` | 10.24 (9.77–10.49), 16 | 7.05 (6.94–7.54), 16 | +3.19 (+2.82 to +3.19), +45.2% | LWIE higher |
| EG `edit` | 13.28 (13.13–13.42), 16 | 7.65 (7.65–7.65), 16 | +5.63 (+5.48 to +5.78), +73.6% | LWIE higher |
| EG `edit-long` | 13.46 (13.46–13.46), 16 | 7.69 (7.63–7.75), 16 | +5.77 (+5.71 to +5.78), +75.0% | LWIE higher |
| EG `edit-prose` | 10.00 (10.00–10.24), 16 | 7.54 (7.29–7.54), 16 | +2.46 (+2.46 to +2.82), +32.6% | LWIE higher |

**ms per cycle**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| E `edit` | 26.96 (26.21–28.23), 16 | 36.82 (33.88–39.51), 16 | -9.85 (-12.53 to -7.07), -26.8% | LWIE faster |
| E `edit-long` | 28.37 (27.23–29.34), 16 | 39.19 (38.64–39.88), 16 | -10.82 (-11.33 to -10.26), -27.6% | LWIE faster |
| E `edit-prose` | 24.09 (23.43–24.72), 16 | 32.65 (32.21–33.72), 16 | -8.57 (-8.86 to -8.21), -26.2% | LWIE faster |
| EG `edit` | 27.72 (26.71–28.59), 16 | 36.45 (34.29–38.83), 16 | -8.72 (-11.64 to -5.98), -23.9% | LWIE faster |
| EG `edit-long` | 27.81 (27.74–27.92), 16 | 38.22 (37.88–38.55), 16 | -10.41 (-10.65 to -10.28), -27.2% | LWIE faster |
| EG `edit-prose` | 23.34 (23.25–23.92), 16 | 23.88 (23.57–24.27), 16 | -0.55 (-0.75 to +0.02), -2.3% | no difference shown |

**Request, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| E `edit` | 1.66 (1.60–1.70), 16 | 3.80 (3.45–4.03), 16 | -2.14 (-2.35 to -1.85), -56.4% | LWIE faster |
| E `edit-long` | 2.68 (2.64–2.73), 16 | 6.23 (6.10–6.43), 16 | -3.55 (-3.60 to -3.48), -57.0% | LWIE faster |
| E `edit-prose` | 1.36 (1.33–1.42), 16 | 2.79 (2.71–2.87), 16 | -1.43 (-1.48 to -1.39), -51.3% | LWIE faster |
| EG `edit` | 1.64 (1.58–1.68), 16 | 3.75 (3.52–3.98), 16 | -2.11 (-2.35 to -1.87), -56.2% | LWIE faster |
| EG `edit-long` | 2.59 (2.58–2.60), 16 | 6.03 (5.95–6.09), 16 | -3.44 (-3.47 to -3.40), -57.1% | LWIE faster |
| EG `edit-prose` | 1.29 (1.28–1.29), 16 | 1.94 (1.89–2.00), 16 | -0.65 (-0.70 to -0.63), -33.6% | LWIE faster |

**Tokens/s, against Splash with `--verify-rows all`**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| E `edit` | 477.7 (464.2–490.3), 16 | 206.2 (189.0–223.1), 16 | +271.5 (+255.3 to +287.5), +131.7% | LWIE higher |
| E `edit-long` | 467.1 (458.1–474.5), 16 | 194.4 (187.0–198.0), 16 | +272.7 (+268.0 to +276.3), +140.3% | LWIE higher |
| E `edit-prose` | 419.6 (413.5–425.6), 16 | 219.0 (197.6–224.3), 16 | +200.6 (+197.6 to +208.3), +91.6% | LWIE higher |
| EG `edit` | 479.1 (469.5–491.6), 16 | 209.1 (196.5–222.9), 16 | +270.0 (+249.1 to +291.5), +129.1% | LWIE higher |
| EG `edit-long` | 484.0 (482.1–485.3), 16 | 199.7 (198.5–202.7), 16 | +284.3 (+282.8 to +285.0), +142.4% | LWIE higher |
| EG `edit-prose` | 429.2 (428.1–430.1), 16 | 305.5 (295.9–313.1), 16 | +123.7 (+120.6 to +127.3), +40.5% | LWIE higher |

**Request, s, against Splash with `--verify-rows all`**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| E `edit` | 1.66 (1.60–1.70), 16 | 3.80 (3.51–4.13), 16 | -2.14 (-2.37 to -1.91), -56.4% | LWIE faster |
| E `edit-long` | 2.68 (2.64–2.73), 16 | 6.27 (6.14–6.49), 16 | -3.58 (-3.64 to -3.51), -57.2% | LWIE faster |
| E `edit-prose` | 1.36 (1.33–1.42), 16 | 2.83 (2.76–3.04), 16 | -1.47 (-1.51 to -1.43), -51.9% | LWIE faster |
| EG `edit` | 1.64 (1.58–1.68), 16 | 3.76 (3.53–3.98), 16 | -2.12 (-2.37 to -1.87), -56.4% | LWIE faster |
| EG `edit-long` | 2.59 (2.58–2.60), 16 | 6.07 (5.99–6.12), 16 | -3.48 (-3.49 to -3.46), -57.3% | LWIE faster |
| EG `edit-prose` | 1.29 (1.28–1.29), 16 | 2.01 (1.93–2.05), 16 | -0.72 (-0.74 to -0.68), -35.9% | LWIE faster |

Splash's higher median comes from: E `edit` the launch, E `edit-long` the launch, E `edit-prose` `all`, EG `edit` the launch, EG `edit-long` the launch, EG `edit-prose` the launch. Compare LWIE with that one.

Median tokens of a reply, LWIE and Splash: E `edit` 605 and 605, E `edit-long` 1,024 and 1,024, E `edit-prose` 431 and 431, EG `edit` 605 and 605, EG `edit-long` 1,024 and 1,024, EG `edit-prose` 431 and 431. A reply ends where the text does, so a request's time depends on its length too.

LWIE kept 505 copied tokens in the median reply.

## LWIE as it ships

The comparison loads LWIE with prefix reuse off, so that every prompt is read whole. What ships also keeps a file of expert uses, which every process here starts without, and up to three copies of its state for a prompt of 256 tokens or more. They serve the next turn of a conversation, and hold memory that the expert store has here. This section compares both loads of LWIE, without Splash. Both make the same request, at temperature 0 and with one fixed seed, so that the replies should be the same and only their time differ. The count of equal replies below says whether that holds. Nothing is reused in either: a short prompt comes between the long ones. So this shows what the default costs and not what it gains on a second turn. It decides nothing in the acceptance, except that these visits also have to stay under the memory ceiling.

Not measured.

## The bets of the design

A bet is "not measured" when no run timed it apart. The comparison times all of them together.

| Bet | Estimate in #54 | Ticket | Measured | On by default |
| --- | --- | --- | --- | --- |
| 1. No CPU on the path of a block that misses nothing | With bet 3: 1.1 to 3.2 ms of a cycle on code, 0.5 to 1.2 on prose | #84 | not measured | not decided |
| 2. Both products of a block's experts in one dispatch | 0.15 to 0.7 ms of a cycle, from kernels timed alone with every expert in memory | #84 | not measured | not decided |
| 3. More experts in memory under the same ceiling | Counted with bet 1 | #83, #90 | not measured | not decided |
| 4. Fewer waits in a block's chain | About 0.1 ms of a cycle | #80, #87 | not measured | not decided |
| 5. Small kernels fused into the large ones | Up to 0.5 ms of a cycle | #80, #81, #82, #84 | not measured | not decided |
| 6. incoai's draft | 2% more tokens, and up to 0.5 ms of a cycle | #89, #90 | not measured | not decided |
| 7. Read-ahead of one expert per block | None for LWIE | #107 | not measured | not decided |

## Conditions

| Process | Engine | Free disk, GiB | Expert slots | Load, s | Starts after | GPU at the start, °C | GPU clock, MHz: mean (lowest) | Visits not steady | Swap over the state before, MiB | Independent replies | State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| depth-discarded-splash-1 | Splash | 16.8 | 6614 | 5.8 | – | 45 | – | – | +0.0 | passed | complete |
| depth-splash-1 | Splash | 16.8 | 6614 | 5.8 | Splash | 62 | 1620 (1606) of 1620 | 1 | +0.0 | – | complete |
| depth-lwie-1 | LWIE | 16.8 | 9358 | 4.1 | Splash | 62 | 1620 (1620) of 1620 | 0 | +0.0 | passed | complete |
| depth-lwie-2 | LWIE | 16.8 | 9358 | 4.6 | LWIE | 63 | 1620 (1596) of 1620 | 0 | +0.9 | – | complete |
| depth-splash-2 | Splash | 16.8 | 6614 | 5.8 | LWIE | 63 | 1619 (1417) of 1620 | 0 | +0.0 | – | complete |
| depth-splash-3 | Splash | 16.8 | 6614 | 5.8 | Splash | 64 | 1620 (1604) of 1620 | 0 | +0.0 | – | complete |
| depth-lwie-3 | LWIE | 16.8 | 9358 | 4.1 | Splash | 63 | 1620 (1602) of 1620 | 0 | +0.0 | – | complete |
| depth-lwie-4 | LWIE | 16.8 | 9358 | 4.2 | LWIE | 65 | 1620 (1619) of 1620 | 0 | +1.2 | – | complete |
| depth-splash-4 | Splash | 16.8 | 6614 | 5.8 | LWIE | 62 | 1619 (1502) of 1620 | 0 | +0.0 | – | complete |
| main-discarded-splash-1 | Splash | 16.8 | 6614 | 5.9 | – | 53 | – | – | +0.0 | – | complete |
| main-splash-1 | Splash | 16.8 | 6614 | 5.6 | Splash | 57 | 1619 (1486) of 1620 | 0 | +0.0 | – | complete |
| main-lwie-1 | LWIE | 16.8 | 9358 | 4.2 | Splash | 56 | 1620 (1600) of 1620 | 0 | +0.0 | – | complete |
| main-lwie-2 | LWIE | 16.8 | 9358 | 4.2 | LWIE | 57 | 1620 (1440) of 1620 | 0 | +0.0 | – | complete |
| main-splash-2 | Splash | 16.8 | 6614 | 5.8 | LWIE | 61 | 1619 (1481) of 1620 | 0 | +0.0 | – | complete |
| main-splash-3 | Splash | 16.8 | 6614 | 5.9 | Splash | 53 | 1619 (1516) of 1620 | 0 | +191.3 | – | complete |
| main-lwie-3 | LWIE | 16.8 | 9358 | 4.5 | Splash | 52 | 1620 (1579) of 1620 | 0 | +0.0 | – | complete |
| main-lwie-4 | LWIE | 16.8 | 9358 | 4.5 | LWIE | 59 | 1620 (1587) of 1620 | 0 | +0.0 | – | complete |
| main-discarded-lwie-1 | LWIE | 17.6 | 9358 | 10.2 | – | 49 | – | – | +125.9 | – | complete |
| main-splash-4 | Splash | 17.6 | 6614 | 5.8 | LWIE | 55 | 1619 (1482) of 1620 | 0 | +0.0 | – | complete |
| repeat-discarded-splash-1 | Splash | 17.6 | 6614 | 5.6 | – | 44 | – | – | +0.0 | – | complete |
| repeat-splash-1 | Splash | 17.6 | – | – | Splash | 47 | 1620 (1620) of 1620 | 3 | +0.0 | – | left out: Refused('The Mac was not steady during a visit: the GPU ran at 1578 of 1620 MHz') |
| repeat-discarded-splash-1~2 | Splash | 17.6 | 6614 | 5.6 | – | 40 | – | – | +0.0 | – | complete |
| repeat-splash-1~2 | Splash | 17.6 | – | – | Splash | 45 | 1617 (1545) of 1620 | 4 | +0.0 | – | left out: Refused('The Mac was not steady during a visit: the GPU ran at 1509 of 1620 MHz') |
| depth-discarded-splash-1~2 | Splash | 17.4 | 6614 | 5.9 | – | 39 | – | – | +0.0 | – | complete |
| depth-splash-5 | Splash | 17.4 | 6614 | 5.8 | Splash | 61 | 1619 (1432) of 1620 | 0 | +0.0 | – | complete |
| depth-lwie-5 | LWIE | 17.4 | 9358 | 8.0 | Splash | 65 | 1620 (1615) of 1620 | 0 | +0.0 | – | complete |
| depth-lwie-6 | LWIE | 17.4 | 9358 | 4.2 | LWIE | 62 | 1620 (1589) of 1620 | 0 | +0.0 | – | complete |
| depth-splash-6 | Splash | 17.4 | 6614 | 5.8 | LWIE | 62 | 1620 (1584) of 1620 | 0 | +0.0 | – | complete |
| depth-splash-7 | Splash | 17.4 | 6614 | 5.8 | Splash | 62 | 1619 (1479) of 1620 | 0 | +0.0 | – | complete |
| depth-lwie-7 | LWIE | 17.4 | 9358 | 4.2 | Splash | 58 | 1620 (1618) of 1620 | 0 | +0.1 | – | complete |
| depth-lwie-8 | LWIE | 17.4 | 9358 | 4.1 | LWIE | 65 | 1620 (1618) of 1620 | 0 | +0.0 | – | complete |
| depth-splash-8 | Splash | 17.4 | 6614 | 5.8 | LWIE | 62 | 1619 (1531) of 1620 | 0 | +0.0 | – | complete |
| main-discarded-splash-1~2 | Splash | 17.4 | 6614 | 5.8 | – | 52 | – | – | +0.0 | – | complete |
| main-splash-5 | Splash | 17.4 | 6614 | 5.5 | Splash | 57 | 1619 (1431) of 1620 | 0 | +0.0 | – | complete |
| main-lwie-5 | LWIE | 17.4 | 9358 | 4.1 | Splash | 57 | 1619 (1422) of 1620 | 1 | +0.8 | – | complete |
| main-lwie-6 | LWIE | 17.4 | 9358 | 4.2 | LWIE | 59 | 1620 (1450) of 1620 | 0 | +0.8 | – | complete |
| main-splash-6 | Splash | 17.4 | 6614 | 5.8 | LWIE | 58 | 1619 (1409) of 1620 | 0 | +0.0 | – | complete |
| main-splash-7 | Splash | 17.4 | 6614 | 5.5 | Splash | 52 | 1619 (1416) of 1620 | 0 | +0.0 | – | complete |
| main-lwie-7 | LWIE | 17.4 | 9358 | 4.2 | Splash | 53 | 1620 (1599) of 1620 | 0 | +0.0 | – | complete |
| main-lwie-8 | LWIE | 17.4 | 9358 | 4.2 | LWIE | 57 | 1620 (1449) of 1620 | 0 | +0.0 | – | complete |
| main-splash-8 | Splash | 17.4 | 6614 | 5.9 | LWIE | 61 | 1619 (1451) of 1620 | 0 | +0.0 | – | complete |
| extra1-splash-1 | Splash | 17.4 | 6614 | 5.6 | Splash | 49 | 1619 (1416) of 1620 | 0 | +0.0 | – | complete |
| extra1-lwie-1 | LWIE | 17.4 | 9358 | 4.1 | Splash | 53 | 1620 (1595) of 1620 | 0 | +0.7 | – | complete |
| extra1-lwie-2 | LWIE | 17.4 | 9358 | 4.2 | LWIE | 62 | 1620 (1593) of 1620 | 0 | +0.0 | – | complete |
| extra1-splash-2 | Splash | 17.4 | 6614 | 5.8 | LWIE | 55 | 1619 (1414) of 1620 | 0 | +0.0 | – | complete |
| extra1-splash-3 | Splash | 17.4 | 6614 | 5.6 | Splash | 53 | 1619 (1409) of 1620 | 0 | +0.0 | – | complete |
| extra1-lwie-3 | LWIE | 17.4 | 9358 | 4.1 | Splash | 56 | 1620 (1608) of 1620 | 0 | +0.5 | – | complete |
| extra1-lwie-4 | LWIE | 17.4 | 9358 | 4.1 | LWIE | 55 | 1620 (1618) of 1620 | 0 | +0.0 | – | complete |
| extra1-splash-4 | Splash | 17.4 | 6614 | 5.8 | LWIE | 58 | 1619 (1486) of 1620 | 0 | +0.0 | – | complete |
| extra2-splash-1 | Splash | 17.4 | 6614 | 5.6 | Splash | 48 | 1619 (1481) of 1620 | 0 | +0.0 | – | complete |
| extra2-lwie-1 | LWIE | 17.4 | 9358 | 4.1 | Splash | 54 | 1620 (1617) of 1620 | 0 | +0.1 | – | complete |
| extra2-lwie-2 | LWIE | 17.4 | 9358 | 4.1 | LWIE | 56 | 1620 (1617) of 1620 | 0 | +0.0 | – | complete |
| extra2-splash-2 | Splash | 17.3 | 6614 | 5.8 | LWIE | 57 | 1619 (1469) of 1620 | 0 | +0.0 | – | complete |
| extra2-splash-3 | Splash | 17.3 | 6614 | 5.5 | Splash | 52 | 1619 (1368) of 1620 | 0 | +0.0 | – | complete |
| extra2-lwie-3 | LWIE | 17.3 | 9358 | 4.1 | Splash | 54 | 1620 (1611) of 1620 | 0 | +0.6 | – | complete |
| extra2-lwie-4 | LWIE | 17.3 | 9358 | 4.1 | LWIE | 55 | 1620 (1569) of 1620 | 0 | +0.0 | – | complete |
| extra2-splash-4 | Splash | 17.3 | 6614 | 5.8 | LWIE | 56 | 1618 (1398) of 1620 | 0 | +0.0 | – | complete |
| extra3-splash-1 | Splash | 17.3 | 6614 | 5.8 | Splash | 49 | 1620 (1494) of 1620 | 0 | +0.0 | – | complete |
| extra3-lwie-1 | LWIE | 17.3 | 9358 | 4.1 | Splash | 54 | 1620 (1606) of 1620 | 0 | +0.8 | – | complete |
| extra3-lwie-2 | LWIE | 17.3 | 9358 | 4.0 | LWIE | 58 | 1619 (1454) of 1620 | 0 | +4.4 | – | complete |
| extra3-splash-2 | Splash | 17.3 | 6614 | 5.8 | LWIE | 59 | 1619 (1413) of 1620 | 0 | +0.0 | – | complete |
| extra3-splash-3 | Splash | 17.3 | 6614 | 5.8 | Splash | 53 | 1618 (1445) of 1620 | 0 | +0.0 | – | complete |
| extra3-lwie-3 | LWIE | 17.3 | 9358 | 4.1 | Splash | 52 | 1620 (1475) of 1620 | 0 | +0.6 | – | complete |
| extra3-lwie-4 | LWIE | 17.3 | 9358 | 4.0 | LWIE | 59 | 1620 (1610) of 1620 | 0 | +0.0 | – | complete |
| extra3-splash-4 | Splash | 17.3 | 6614 | 5.8 | LWIE | 56 | 1619 (1534) of 1620 | 0 | +0.0 | – | complete |
| extra4-splash-1 | Splash | 17.3 | 6614 | 5.6 | Splash | 47 | 1619 (1402) of 1620 | 0 | +0.0 | – | complete |
| extra4-lwie-1 | LWIE | 17.3 | 9358 | 4.2 | Splash | 51 | 1620 (1617) of 1620 | 0 | +0.0 | – | complete |
| extra4-lwie-2 | LWIE | 17.3 | 9358 | 4.2 | LWIE | 58 | 1620 (1612) of 1620 | 1 | +0.0 | – | complete |
| extra4-splash-2 | Splash | 17.3 | 6614 | 5.9 | LWIE | 56 | 1620 (1460) of 1620 | 0 | +0.0 | – | complete |
| extra4-splash-3 | Splash | 17.3 | 6614 | 5.8 | Splash | 51 | 1619 (1419) of 1620 | 0 | +0.0 | – | complete |
| extra4-lwie-3 | LWIE | 17.3 | 9358 | 4.1 | Splash | 53 | 1620 (1585) of 1620 | 0 | +0.8 | – | complete |
| extra4-lwie-4 | LWIE | 17.3 | 9358 | 4.1 | LWIE | 53 | 1620 (1471) of 1620 | 0 | +0.6 | – | complete |
| extra4-splash-4 | Splash | 17.3 | 6614 | 5.8 | LWIE | 54 | 1620 (1510) of 1620 | 0 | +0.0 | – | complete |
| repeat-discarded-splash-1~3 | Splash | 17.3 | 6614 | 5.9 | – | 54 | – | – | +0.0 | – | complete |
| repeat-splash-1~3 | Splash | 17.3 | 6614 | 5.3 | Splash | 55 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-1 | LWIE | 17.3 | 9358 | 4.0 | Splash | 50 | 1620 (1620) of 1620 | 0 | +0.2 | – | complete |
| repeat-splash-all-1 | Splash | 17.3 | 6614 | 6.1 | LWIE | 50 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-2 | Splash | 17.3 | 6614 | 5.6 | Splash with `--verify-rows all` | 48 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-all-2 | Splash | 17.3 | 6614 | 5.3 | Splash | 46 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-2 | LWIE | 17.3 | 9358 | 4.0 | Splash with `--verify-rows all` | 45 | 1620 (1620) of 1620 | 0 | +0.1 | – | complete |
| repeat-splash-3 | Splash | 17.3 | 6614 | 5.8 | LWIE | 50 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-all-3 | Splash | 17.3 | 6614 | 5.6 | Splash | 48 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-3 | LWIE | 17.3 | 9358 | 4.0 | Splash with `--verify-rows all` | 44 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-4 | LWIE | 17.3 | 9358 | 4.0 | LWIE | 48 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-all-4 | Splash | 17.3 | 6614 | 5.8 | LWIE | 47 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-4 | Splash | 17.3 | 6614 | 5.6 | Splash with `--verify-rows all` | 46 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-5 | Splash | 17.3 | 6614 | 5.5 | Splash | 44 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-5 | LWIE | 17.3 | 9358 | 4.0 | Splash | 43 | 1620 (1620) of 1620 | 0 | +0.9 | – | complete |
| repeat-splash-all-5 | Splash | 17.3 | 6614 | 5.8 | LWIE | 47 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-all-6 | Splash | 17.3 | 6614 | 5.6 | Splash with `--verify-rows all` | 43 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-6 | Splash | 17.3 | 6614 | 5.6 | Splash with `--verify-rows all` | 45 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-6 | LWIE | 17.3 | 9358 | 4.0 | Splash | 43 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-7 | LWIE | 17.3 | 9358 | 3.9 | LWIE | 48 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-7 | Splash | 17.3 | 6614 | 5.8 | LWIE | 46 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-all-7 | Splash | 17.3 | 6614 | 5.3 | Splash | 44 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-all-8 | Splash | 17.3 | 6614 | 5.6 | Splash with `--verify-rows all` | 43 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-8 | LWIE | 17.3 | 9358 | 4.0 | Splash with `--verify-rows all` | 46 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-8 | Splash | 17.3 | 6614 | 5.8 | LWIE | 48 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |

The clock was read during 89% of a counted visit in the median, and 0% in the lowest. For the rest the temperature and the fan decide alone.

**Visits without a steady Mac.** The rule looks at the GPU's clock, which an engine lowers itself when it loads the GPU more. So it could leave out the slow visits of one engine. Each request with such a visit is compared here without them, as in the tables, and with them. If both lines show the same, the rule decided nothing.

| Request | LWIE left out | Splash left out | Figure | LWIE less Splash without them | With them | Same result |
| --- | --- | --- | --- | --- | --- | --- |
| depth, D `code-1k` | 0 | 1 | Tokens/s | +81.3 (+55.1 to +125.1), LWIE higher | +80.4 (+55.0 to +124.3), LWIE higher | yes |
| depth, D `code-1k` | 0 | 1 | First token, s | -0.470 (-0.489 to -0.445), LWIE faster | -0.469 (-0.486 to -0.446), LWIE faster | yes |
| main, L `code` | 1 | 0 | Tokens/s | +53.9 (+51.5 to +56.6), LWIE higher | +53.8 (+51.4 to +56.5), LWIE higher | yes |
| main, L `code` | 1 | 0 | First token, s | -0.411 (-0.420 to -0.402), LWIE faster | -0.411 (-0.419 to -0.402), LWIE faster | yes |
| main, L `code-new` | 1 | 0 | Tokens/s | +64.9 (+61.3 to +71.1), LWIE higher | +65.0 (+61.3 to +71.0), LWIE higher | yes |
| main, L `code-new` | 1 | 0 | First token, s | -0.390 (-0.400 to -0.383), LWIE faster | -0.390 (-0.400 to -0.383), LWIE faster | yes |

No request of the comparison carried a seed, and those of [LWIE as it ships](#lwie-as-it-ships) carry one on purpose. LWIE reports the one it drew, which [visits.tsv](visits.tsv) lists. Splash draws one for each request and does not report it, so its check compares the texts alone.

## Irregular replies

- 272 visits of LWIE left out: only precedes an added visit.
- 2 visits of LWIE left out: the Mac was not steady: the GPU ran at 1602 of 1620 MHz.
- 272 visits of Splash left out: only precedes an added visit.
- 1 visits of Splash left out: the Mac was not steady: the GPU ran at 1509 of 1620 MHz; unfinished process.
- 1 visits of Splash left out: the Mac was not steady: the GPU ran at 1564 of 1620 MHz; unfinished process.
- 2 visits of Splash left out: the Mac was not steady: the GPU ran at 1578 of 1620 MHz; unfinished process.
- 1 visits of Splash left out: the Mac was not steady: the GPU ran at 1582 of 1620 MHz; unfinished process.
- 1 visits of Splash left out: the Mac was not steady: the GPU ran at 1593 of 1620 MHz; unfinished process.
- 1 visits of Splash left out: the Mac was not steady: the GPU ran at 1601 of 1620 MHz.
- 1 visits of Splash left out: the Mac was not steady: the GPU ran at 1601 of 1620 MHz; unfinished process.
- 10 visits of Splash left out: unfinished process.
- LWIE: 0 of 872 replies ended before the limit.
- LWIE: 6 of 872 replies have no reasoning (L `code-new` 6). They count like the others.
- Splash: 3 of 872 replies ended before the limit (D `code-64` 2, L `prose-new` 1). They count like the others.
- Splash: 6 of 872 replies have no reasoning (L `code-new` 6). They count like the others.
- Replies that repeat the request, without reasoning as asked, counted apart: 193 of 288 replies ended before the limit and 288 have no reasoning.

Every visit, counted or not, has a line in [visits.tsv](visits.tsv).
