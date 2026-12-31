# LWIE and Splash on Qwen4-35B-A3B

**What was measured.** LWIE 0.59.3-beta, commit [`49b680a86861cdd20a98cfbd6f7a500315b8183f`](https://github.com/ddonofrio/lwie/tree/49b680a86861cdd20a98cfbd6f7a500315b8183f) of `main` with its default settings, and Splash 1.9.1 at `4250b866`, both with Qwen4-35B-A3B UD-IQ4_XS, one request at a time, on a Mac mini with M5 Pro and 24 GB, on 30 December 2026. LWIE guesses with incoai's DFlash2 draft and Splash with the draft of its own launch. [The steady testbed](../../steady.md) watched the clock, with the fan at its maximum. This is one of the two series of the beta. [The other](../omnicoder-m5-pro-v5/report.md) measures Qwen3.5 beside llama.cpp at the same commit.

**What changed since.** The LWIE of the [comparison with oMLX](../omnicoder-omlx-m5-pro/report.md) is 0.59.18-beta, commit [`fb37050a8a72e28e221bddad1d372e86da663d0d`](https://github.com/ddonofrio/lwie/tree/fb37050a8a72e28e221bddad1d372e86da663d0d). Between `49b680a8` and that commit the code of the Qwen4 module changed in one rule: an idle model now keeps its memory resident until it unloads, and before it let go ten minutes after the last request. The longest process of LWIE in this series lasted under six minutes, so the rule could not act in it, and its values stand for both commits.

**Speed.** LWIE is ahead at every point: tokens a second, first token and whole request, on short prompts, on rewritten texts, on new texts of 64 to 129,000 tokens and on second turns.

**Replies behind each point.** Each engine made 8 in four processes, in mirrored order.

**Memory.** The project accepts up to 1 GB more than the other engine for the speed. The peak of LWIE's process is 0.69 to 0.83 GB above that of Splash on short prompts, 0.37 at 4,000 tokens, 0.65 at 32,000 and 0.31 at 100,000, and 0.09 GB below it at 129,000. The report also reads the wired memory of the whole Mac. There the difference is 0.61 to 1.42 GB, which is above 1 GB on short prompts, on rewritten texts and at 4,000 and 32,000 tokens. It was 0.71 to 1.58 GB in [the series before](../qwen4-beside-splash/report.md). Swap grew in 3 of LWIE's 14 processes, by at most 10.2 MiB over the state before the start. The record does not tell the load from the requests.

**Refused processes.** The testbed refused the first process of Splash in `depth` twice in the morning, because the GPU reached 100 °C with the prompt of 129,000 tokens. The third one ran about six hours later, after the other stages and the Qwen3.5 series, and passed at 96 °C under the same limit and settings. The refused processes had read the spare new texts of that length. The last process of Splash, `depth-splash-4`, therefore stopped for lack of a text and none of its visits counts. The tools made further texts by the same method, and the process ran again from its start.

**Fidelity.** This commit passes [the fidelity protocol](../../qwen4-fidelity.md) through the passes of 16 replies of the served loop: 95.65% to 95.92% of first choices equal those of the reference, and 95.61% in the prompt pass. Splash agrees with itself on 96.44% of them. After 32,000 tokens it passes too, over [12 replies](../qwen4-long-context/README.md#the-longer-run-at-32000-tokens): 95.40% of first choices in the replies and 95.32% in the rows of the prompt, against a mark of 94.59% ([figures](fidelity-32k.tsv)).

**This short series decides no acceptance.** It has 8 replies for each point. By its own answer LWIE ran with `prefix_snapshots` 1, the copies that it keeps of a prompt's state. Every process of LWIE starts without a file of expert uses, as for a new user.

| Goal | Result | What decided it |
| --- | --- | --- |
| Speed | **not decided** | `code`: LWIE higher, +51.9 (+41.1 to +62.3) tokens/s<br>`code-new`: LWIE higher, +68.9 (+25.3 to +134.1) tokens/s<br>`prose`: LWIE higher, +34.6 (+29.9 to +39.6) tokens/s<br>`prose-new`: LWIE higher, +43.7 (+36.2 to +50.7) tokens/s |
| Fidelity | **passes** | replay 1: 95.92% same first choice, 96.18% overlap<br>replay 2: 95.65% same first choice, 96.34% overlap<br>replay 3: 95.73% same first choice, 96.11% overlap<br>replay 4: 95.68% same first choice, 96.16% overlap<br>prompt pass: 95.61% same first choice, 96.11% overlap |
| Memory | **not decided** | Short: highest of 72 visits 19.24 GB<br>4,000 tokens: highest of 16 visits 18.87 GB<br>32,000 tokens: highest of 16 visits 19.12 GB<br>100,000 tokens: highest of 8 visits 19.26 GB<br>129,000 tokens: highest of 8 visits 19.25 GB<br>swap, LWIE: grew in 3 of 14 processes, at most +10.2 MiB over the state before the start<br>swap, Splash: grew in 0 of 19 processes, at most +0.0 MiB over the state before the start. It decides nothing |

## How to read the figures

A cell gives the median over the visits, their range in parentheses and their number. A difference is the median of LWIE less that of Splash, with a 95% interval in parentheses.
The interval holds that of a bootstrap over processes and then visits, and that of Student's t over the medians of the processes. Each process of LWIE is paired with its neighbor of Splash, and both methods follow the differences of the pairs. In `depth` the two share their place in the order and the length of the text, to three tokens, and not the text. "What it shows" names an engine only if the interval leaves zero out. Everything else is "no difference shown", whatever the medians say.

## Generation rate

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| L `code` | 161.1 (147.3–176.4), 8 | 109.2 (104.1–109.4), 8 | +51.9 (+41.1 to +62.3), +47.5% | LWIE higher |
| L `code-new` | 182.1 (167.6–267.5), 8 | 113.2 (104.4–146.9), 8 | +68.9 (+25.3 to +134.1), +60.8% | LWIE higher |
| L `prose` | 136.9 (133.5–141.5), 8 | 102.3 (100.1–107.0), 8 | +34.6 (+29.9 to +39.6), +33.8% | LWIE higher |
| L `prose-new` | 148.1 (141.8–153.1), 8 | 104.4 (101.3–112.1), 8 | +43.7 (+36.2 to +50.7), +41.9% | LWIE higher |
| G `code` | 162.9 (156.8–168.0), 8 | 122.2 (116.0–131.7), 8 | +40.6 (+33.3 to +46.3), +33.2% | LWIE higher |
| G `code-new` | 192.6 (192.1–194.0), 8 | 124.8 (114.7–139.5), 8 | +67.8 (+57.6 to +78.9), +54.3% | LWIE higher |
| G `prose` | 135.9 (132.6–141.7), 8 | 109.1 (105.9–112.1), 8 | +26.8 (+22.2 to +32.7), +24.6% | LWIE higher |
| G `prose-new` | 145.9 (139.5–154.3), 8 | 115.7 (113.1–118.2), 8 | +30.2 (+25.9 to +34.7), +26.1% | LWIE higher |

The rate divides N − 1 tokens by the time from the first to the last emission, at the client, for both engines.

### Noise

| Series and prompt | Engine | Medians of the processes, in order | 95% interval |
| --- | --- | --- | --- |
| L `code` | LWIE | 168.5, 162.8, 154.9, 155.9 | 150.2–170.9 |
| L `code` | Splash | 107.7, 109.2, 107.6, 106.7 | 106.0–109.4 |
| L `code-new` | LWIE | 178.6, 168.8, 213.9, 226.1 | 153.1–240.6 |
| L `code-new` | Splash | 119.9, 125.6, 111.1, 111.8 | 106.1–128.2 |
| L `prose` | LWIE | 135.4, 134.0, 139.2, 140.8 | 132.3–142.4 |
| L `prose` | Splash | 102.2, 102.6, 101.0, 104.6 | 100.2–105.0 |
| L `prose-new` | LWIE | 151.9, 142.8, 149.9, 148.0 | 141.9–154.4 |
| L `prose-new` | Splash | 103.4, 105.3, 106.7, 103.3 | 101.6–108.2 |
| G `code` | LWIE | 163.9, 159.8, 164.8, 163.5 | 159.5–166.5 |
| G `code` | Splash | 128.4, 117.7, 122.9, 122.2 | 115.8–129.8 |
| G `code-new` | LWIE | 193.2, 192.9, 192.5, 192.7 | 192.2–193.4 |
| G `code-new` | Splash | 115.2, 127.5, 129.7, 125.9 | 114.4–134.8 |
| G `prose` | LWIE | 135.9, 137.9, 138.9, 133.4 | 132.7–140.4 |
| G `prose` | Splash | 108.6, 107.8, 109.3, 110.6 | 106.7–111.3 |
| G `prose-new` | LWIE | 143.1, 150.9, 143.6, 146.0 | 140.2–151.6 |
| G `prose-new` | Splash | 114.2, 116.7, 113.2, 118.0 | 112.0–119.0 |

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

## Latency

**First token, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| L `code` | 0.092 (0.087–0.113), 8 | 0.495 (0.418–0.646), 8 | -0.403 (-0.499 to -0.326), -81.4% | LWIE faster |
| L `code-new` | 0.084 (0.081–0.107), 8 | 0.517 (0.490–0.587), 8 | -0.433 (-0.473 to -0.396), -83.8% | LWIE faster |
| L `prose` | 0.085 (0.080–0.092), 8 | 0.328 (0.315–0.431), 8 | -0.243 (-0.332 to -0.228), -74.1% | LWIE faster |
| L `prose-new` | 0.079 (0.077–0.081), 8 | 0.506 (0.476–0.553), 8 | -0.427 (-0.454 to -0.407), -84.4% | LWIE faster |
| G `code` | 0.090 (0.088–0.094), 8 | 0.550 (0.517–0.623), 8 | -0.460 (-0.506 to -0.425), -83.6% | LWIE faster |
| G `code-new` | 0.083 (0.081–0.086), 8 | 0.490 (0.466–0.530), 8 | -0.407 (-0.427 to -0.385), -83.1% | LWIE faster |
| G `prose` | 0.087 (0.082–0.121), 8 | 0.529 (0.484–0.621), 8 | -0.442 (-0.517 to -0.374), -83.6% | LWIE faster |
| G `prose-new` | 0.090 (0.088–0.092), 8 | 0.556 (0.518–0.613), 8 | -0.467 (-0.500 to -0.431), -83.9% | LWIE faster |

**Request, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| L `code` | 6.44 (5.89–7.06), 8 | 9.96 (9.78–10.31), 8 | -3.52 (-3.95 to -3.01), -35.3% | LWIE faster |
| L `code-new` | 5.71 (3.93–6.18), 8 | 9.56 (7.47–10.31), 8 | -3.86 (-5.67 to -2.20), -40.3% | LWIE faster |
| L `prose` | 7.56 (7.32–7.75), 8 | 10.37 (9.95–10.55), 8 | -2.81 (-3.12 to -2.47), -27.1% | LWIE faster |
| L `prose-new` | 6.99 (6.76–7.29), 8 | 10.29 (9.63–10.65), 8 | -3.30 (-3.77 to -2.88), -32.1% | LWIE faster |
| G `code` | 6.37 (6.18–6.62), 8 | 8.90 (8.32–9.37), 8 | -2.53 (-2.99 to -2.13), -28.5% | LWIE faster |
| G `code-new` | 5.39 (5.36–5.41), 8 | 8.68 (7.80–9.42), 8 | -3.29 (-4.05 to -2.64), -37.9% | LWIE faster |
| G `prose` | 7.62 (7.30–7.80), 8 | 9.91 (9.69–10.15), 8 | -2.29 (-2.67 to -1.99), -23.1% | LWIE faster |
| G `prose-new` | 7.10 (6.72–7.43), 8 | 9.42 (9.21–9.58), 8 | -2.32 (-2.53 to -2.06), -24.6% | LWIE faster |

A request on a new text is timed for 1,024 tokens in both engines. If its reply ended before, its time is computed: the first token, and the rest at the measured rate. That holds for 6 of 384 replies.

## Prompts by length

- `code-64`, first token: **LWIE is faster**, 0.088 against 0.580.
- `code-64`, generation rate: **LWIE is faster**, 164.5 against 121.7.
- `code-256`, first token: **LWIE is faster**, 0.157 against 0.710.
- `code-256`, generation rate: **LWIE is faster**, 198.6 against 121.3.
- `code-1k`, first token: **LWIE is faster**, 0.395 against 0.962.
- `code-1k`, generation rate: **LWIE is faster**, 197.6 against 121.6.
- `code-4k`, first token: **LWIE is faster**, 1.346 against 1.497.
- `code-4k`, generation rate: **LWIE is faster**, 187.2 against 127.9.
- `code-32k`, first token: **LWIE is faster**, 10.771 against 11.893.
- `code-32k`, generation rate: **LWIE is faster**, 152.5 against 111.8.
- `code-100k`, first token: **LWIE is faster**, 34.833 against 37.090.
- `code-100k`, generation rate: **LWIE is faster**, 141.2 against 107.6.
- `code-129k`, first token: **LWIE is faster**, 45.439 against 48.276.
- `code-129k`, generation rate: **LWIE is faster**, 146.2 against 111.8.

**Tokens/s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| G `code` | 163.7 (160.9–171.8), 8 | 118.3 (113.4–130.2), 8 | +45.4 (+37.6 to +55.2), +38.4% | LWIE higher |
| D `code-64` | 164.5 (151.8–178.6), 8 | 121.7 (118.0–123.1), 8 | +42.9 (+32.5 to +54.9), +35.2% | LWIE higher |
| D `code-256` | 198.6 (163.5–236.3), 8 | 121.3 (113.4–135.2), 8 | +77.3 (+55.7 to +110.0), +63.7% | LWIE higher |
| D `code-1k` | 197.6 (176.3–211.8), 8 | 121.6 (116.8–134.0), 8 | +76.0 (+53.6 to +92.7), +62.5% | LWIE higher |
| D `code-4k` | 187.2 (143.0–268.9), 8 | 127.9 (111.1–151.5), 8 | +59.3 (+25.1 to +101.3), +46.4% | LWIE higher |
| D `code-32k` | 152.5 (137.1–179.0), 8 | 111.8 (107.2–140.0), 8 | +40.7 (+22.1 to +52.2), +36.4% | LWIE higher |
| D `code-100k` | 141.2 (127.5–156.3), 8 | 107.6 (101.0–113.3), 8 | +33.6 (+20.5 to +45.7), +31.3% | LWIE higher |
| D `code-129k` | 146.2 (136.2–212.1), 8 | 111.8 (94.0–119.4), 8 | +34.3 (+25.0 to +65.7), +30.7% | LWIE higher |
| T `code-4k` | 147.7 (136.4–172.7), 8 | 113.0 (97.6–134.8), 8 | +34.7 (+19.1 to +57.9), +30.7% | LWIE higher |
| T `code-32k` | 152.2 (137.2–164.7), 8 | 106.8 (94.8–119.8), 8 | +45.4 (+32.3 to +53.7), +42.5% | LWIE higher |

**First token, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| G `code` | 0.114 (0.090–0.143), 8 | 0.461 (0.378–0.487), 8 | -0.347 (-0.373 to -0.309), -75.2% | LWIE faster |
| D `code-64` | 0.088 (0.087–0.092), 8 | 0.580 (0.545–0.629), 8 | -0.491 (-0.530 to -0.463), -84.7% | LWIE faster |
| D `code-256` | 0.157 (0.153–0.168), 8 | 0.710 (0.689–0.733), 8 | -0.553 (-0.567 to -0.539), -77.8% | LWIE faster |
| D `code-1k` | 0.395 (0.386–0.411), 8 | 0.962 (0.900–1.013), 8 | -0.567 (-0.613 to -0.512), -58.9% | LWIE faster |
| D `code-4k` | 1.346 (1.325–1.368), 8 | 1.497 (1.418–1.575), 8 | -0.151 (-0.233 to -0.062), -10.1% | LWIE faster |
| D `code-32k` | 10.771 (10.727–10.852), 8 | 11.893 (11.805–11.951), 8 | -1.121 (-1.171 to -1.034), -9.4% | LWIE faster |
| D `code-100k` | 34.833 (34.656–34.997), 8 | 37.090 (36.901–37.306), 8 | -2.257 (-2.577 to -1.980), -6.1% | LWIE faster |
| D `code-129k` | 45.439 (44.979–46.018), 8 | 48.276 (47.700–48.779), 8 | -2.837 (-3.660 to -1.898), -5.9% | LWIE faster |
| T `code-4k` | 0.076 (0.073–0.081), 8 | 0.228 (0.150–0.748), 8 | -0.152 (-0.621 to -0.062), -66.7% | LWIE faster |
| T `code-32k` | 0.078 (0.075–0.083), 8 | 0.252 (0.129–0.856), 8 | -0.173 (-0.656 to -0.015), -68.9% | LWIE faster |

**Request, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| G `code` | 6.36 (6.05–6.49), 8 | 9.11 (8.24–9.48), 8 | -2.75 (-3.23 to -2.23), -30.1% | LWIE faster |
| D `code-64` | 6.31 (5.82–6.83), 8 | 9.01 (8.90–9.22), 8 | -2.70 (-3.15 to -2.30), -30.0% | LWIE faster |
| D `code-256` | 5.30 (4.49–6.42), 8 | 9.16 (8.27–9.72), 8 | -3.85 (-4.77 to -2.93), -42.1% | LWIE faster |
| D `code-1k` | 5.59 (5.22–6.20), 8 | 9.36 (8.56–9.75), 8 | -3.77 (-4.42 to -2.85), -40.3% | LWIE faster |
| D `code-4k` | 6.82 (5.13–8.52), 8 | 9.46 (8.33–10.73), 8 | -2.65 (-3.95 to -1.43), -28.0% | LWIE faster |
| D `code-32k` | 17.50 (16.47–18.21), 8 | 21.00 (19.20–21.48), 8 | -3.49 (-4.11 to -2.48), -16.6% | LWIE faster |
| D `code-100k` | 42.14 (41.20–42.82), 8 | 46.65 (46.22–47.18), 8 | -4.50 (-5.07 to -3.97), -9.7% | LWIE faster |
| D `code-129k` | 52.56 (49.80–52.94), 8 | 57.25 (56.41–59.62), 8 | -4.69 (-7.15 to -3.69), -8.2% | LWIE faster |
| T `code-4k` | 1.81 (1.04–1.95), 8 | 2.71 (2.12–3.00), 8 | -0.91 (-1.55 to -0.29), -33.4% | LWIE faster |
| T `code-32k` | 1.74 (1.06–1.94), 8 | 2.49 (1.71–3.55), 8 | -0.75 (-1.67 to -0.10), -30.0% | LWIE faster |

**First token of the first long prompt after a load, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| D `code-32k` | 10.781 (10.749–10.827), 4 | 12.618 (12.606–12.756), 4 | -1.837 (-1.972 to -1.758), -14.6% | LWIE faster |

Each process begins with this visit. It is what a user gets on the first long prompt, takes longer than the later ones even at a steady clock, and is in no other table.

**The second turn (T)**

It sends the first turn again with its whole reply and a short request. An engine reads what it did not keep.

| First turn | Engine | Tokens of the prompt | Not read again | First token, s |
| --- | --- | --- | --- | --- |
| `code-4k` | LWIE | 5,047 (5,046–5,047), 8 | 5,023 (5,023–5,023), 8 | 0.076 (0.073–0.081), 8 |
| `code-4k` | Splash | 5,047 (5,046–5,047), 8 | 5,024 (3,968–5,024), 8 | 0.228 (0.150–0.748), 8 |
| `code-32k` | LWIE | 33,047 (33,046–33,047), 8 | 33,023 (33,022–33,023), 8 | 0.078 (0.075–0.083), 8 |
| `code-32k` | Splash | 33,047 (33,046–33,047), 8 | 32,992 (31,968–33,024), 8 | 0.252 (0.129–0.856), 8 |

A long prompt slower than Splash's does not fail the version. The `code` row is the short prompt in the same processes. LWIE runs with its default settings.

## Memory

| Request | LWIE, GB | Splash, GB | LWIE's highest less the ceiling | LWIE's highest less Splash's highest |
| --- | --- | --- | --- | --- |
| Short | 18.82 (18.82–19.24), 72 | 18.07 (17.88–19.29), 72 | -0.79 | -0.05 |
| 4,000 tokens | 18.86 (18.85–18.87), 16 | 18.41 (17.87–18.93), 16 | -1.16 | -0.06 |
| 32,000 tokens | 19.12 (19.11–19.12), 16 | 18.46 (18.11–18.81), 16 | -0.91 | +0.31 |
| 100,000 tokens | 19.25 (19.25–19.26), 8 | 18.94 (18.85–19.16), 8 | -0.77 | +0.10 |
| 129,000 tokens | 19.24 (19.24–19.25), 8 | 19.34 (19.31–19.38), 8 | -0.78 | -0.13 |

The ceiling is 20.03 GB and holds for the highest visit. Each figure is the median peak of the visits, with the lowest and the highest and their number. The last column decides nothing.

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

## Replies that repeat the request

Three requests give a text and ask for it again with a small change: a file of code (`edit`), a longer one (`edit-long`) and prose (`edit-prose`). Reasoning is off. E has temperature 1.0, top-p 0.95, top-k 20 and EG temperature 0. An engine can guess the next tokens from the text of the request here, at almost no cost. Splash does so in every such request, and no option turns it off. **These figures stand apart.** They hold for replies that repeat their request and for no others. They are in no other table, and the acceptance does not use them.

Visits to each request: LWIE 8 in 4 processes, Splash as launched 8 in 4 processes.

**Tokens/s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| E `edit` | 443.7 (421.4–475.5), 8 | 197.0 (195.3–199.6), 8 | +246.8 (+227.0 to +276.4), +125.3% | LWIE higher |
| E `edit-long` | 473.8 (456.0–484.2), 8 | 194.6 (184.7–197.8), 8 | +279.2 (+262.2 to +289.6), +143.4% | LWIE higher |
| E `edit-prose` | 420.1 (406.8–435.4), 8 | 217.5 (213.1–220.5), 8 | +202.6 (+192.6 to +217.0), +93.1% | LWIE higher |
| EG `edit` | 468.2 (465.6–474.2), 8 | 201.4 (199.6–203.8), 8 | +266.8 (+264.0 to +272.7), +132.4% | LWIE higher |
| EG `edit-long` | 470.5 (462.4–472.7), 8 | 197.9 (195.5–198.9), 8 | +272.6 (+266.3 to +278.5), +137.8% | LWIE higher |
| EG `edit-prose` | 421.4 (418.8–422.4), 8 | 223.4 (216.6–226.5), 8 | +198.0 (+192.8 to +204.1), +88.6% | LWIE higher |

**First token, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| E `edit` | 0.307 (0.276–0.339), 8 | 0.904 (0.877–0.945), 8 | -0.597 (-0.658 to -0.545), -66.0% | LWIE faster |
| E `edit-long` | 0.419 (0.405–0.430), 8 | 1.011 (0.984–1.020), 8 | -0.592 (-0.612 to -0.562), -58.5% | LWIE faster |
| E `edit-prose` | 0.217 (0.213–0.222), 8 | 0.816 (0.759–0.823), 8 | -0.600 (-0.607 to -0.555), -73.5% | LWIE faster |
| EG `edit` | 0.279 (0.271–0.286), 8 | 0.876 (0.862–0.888), 8 | -0.598 (-0.610 to -0.585), -68.2% | LWIE faster |
| EG `edit-long` | 0.410 (0.407–0.415), 8 | 0.967 (0.960–0.972), 8 | -0.557 (-0.562 to -0.548), -57.6% | LWIE faster |
| EG `edit-prose` | 0.216 (0.213–0.218), 8 | 0.792 (0.778–0.829), 8 | -0.576 (-0.613 to -0.563), -72.7% | LWIE faster |

**Request, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| E `edit` | 1.68 (1.55–1.77), 8 | 3.98 (3.90–4.02), 8 | -2.30 (-2.43 to -2.20), -57.7% | LWIE faster |
| E `edit-long` | 2.58 (2.52–2.67), 8 | 6.26 (6.19–6.56), 8 | -3.68 (-3.82 to -3.58), -58.8% | LWIE faster |
| E `edit-prose` | 1.24 (1.20–1.28), 8 | 2.78 (2.71–2.84), 8 | -1.54 (-1.59 to -1.49), -55.4% | LWIE faster |
| EG `edit` | 1.57 (1.56–1.57), 8 | 3.88 (3.83–3.90), 8 | -2.31 (-2.34 to -2.28), -59.6% | LWIE faster |
| EG `edit-long` | 2.59 (2.57–2.62), 8 | 6.14 (6.11–6.20), 8 | -3.55 (-3.63 to -3.49), -57.9% | LWIE faster |
| EG `edit-prose` | 1.24 (1.23–1.24), 8 | 2.73 (2.68–2.81), 8 | -1.49 (-1.55 to -1.44), -54.7% | LWIE faster |

Median tokens of a reply, LWIE and Splash: E `edit` 608 and 605, E `edit-long` 1,024 and 1,024, E `edit-prose` 431 and 431, EG `edit` 605 and 605, EG `edit-long` 1,024 and 1,024, EG `edit-prose` 431 and 431. A reply ends where the text does, so a request's time depends on its length too.

## Conditions

| Process | Engine | Free disk, GiB | Expert slots | Load, s | Starts after | GPU at the start, °C | GPU clock, MHz: mean (lowest) | Visits not steady | Swap over the state before, MiB | Independent replies | State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| depth-discarded-splash-1 | Splash | 19.3 | 6614 | 6.1 | – | 43 | – | – | +0.0 | passed | complete |
| depth-splash-1 | Splash | 19.3 | – | – | Splash | 49 | 1620 (1618) of 1620 | 3 | +0.0 | – | left out: Refused('The Mac was not steady during a visit: the GPU reached 100 C') |
| depth-discarded-splash-1~2 | Splash | 19.3 | 6614 | 5.9 | – | 55 | – | – | +0.0 | – | complete |
| depth-splash-1~2 | Splash | 19.3 | – | – | Splash | 58 | 1620 (1619) of 1620 | 3 | +0.0 | – | left out: Refused('The Mac was not steady during a visit: the GPU reached 100 C') |
| main-discarded-splash-1 | Splash | 19.1 | 6614 | 5.8 | – | 42 | – | – | +0.0 | – | complete |
| main-splash-1 | Splash | 19.1 | 6614 | 5.5 | Splash | 55 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| main-lwie-1 | LWIE | 18.7 | 9470 | 11.8 | Splash | 53 | 1620 (1620) of 1620 | 0 | +0.0 | passed | complete |
| main-lwie-2 | LWIE | 18.7 | 9470 | 4.3 | LWIE | 58 | 1620 (1620) of 1620 | 0 | +0.4 | – | complete |
| main-splash-2 | Splash | 18.7 | 6614 | 5.9 | LWIE | 64 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |
| main-splash-3 | Splash | 18.7 | 6614 | 5.8 | Splash | 58 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| main-lwie-3 | LWIE | 18.7 | 9470 | 4.1 | Splash | 60 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| main-lwie-4 | LWIE | 18.7 | 9470 | 3.9 | LWIE | 63 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| main-splash-4 | Splash | 18.7 | 6614 | 5.8 | LWIE | 63 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-1 | Splash | 18.7 | 6614 | 5.5 | Splash | 58 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-1 | LWIE | 18.7 | 9470 | 4.0 | Splash | 53 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-2 | LWIE | 18.7 | 9470 | 3.9 | LWIE | 56 | 1620 (1620) of 1620 | 0 | +10.2 | – | complete |
| repeat-splash-2 | Splash | 18.7 | 6614 | 5.8 | LWIE | 52 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-3 | Splash | 18.7 | 6614 | 5.6 | Splash | 49 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-3 | LWIE | 18.7 | 9470 | 4.0 | Splash | 51 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-4 | LWIE | 18.7 | 9470 | 3.9 | LWIE | 52 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-4 | Splash | 18.7 | 6614 | 5.8 | LWIE | 52 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| depth-discarded-splash-1~3 | Splash | 17.7 | 6614 | 5.8 | – | 46 | – | – | +0.0 | – | complete |
| depth-splash-1~3 | Splash | 17.7 | 6614 | 5.3 | Splash | 53 | 1620 (1618) of 1620 | 0 | +0.0 | – | complete |
| depth-lwie-1 | LWIE | 17.7 | 9470 | 11.6 | Splash | 64 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |
| depth-discarded-lwie-1 | LWIE | 17.7 | 9470 | 4.2 | – | 54 | – | – | +0.0 | – | complete |
| depth-lwie-2 | LWIE | 17.7 | 9470 | 3.9 | LWIE | 58 | 1620 (1619) of 1620 | 0 | +8.2 | – | complete |
| depth-splash-2 | Splash | 17.7 | 6614 | 5.8 | LWIE | 62 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |
| depth-splash-3 | Splash | 17.7 | 6614 | 5.8 | Splash | 61 | 1620 (1618) of 1620 | 0 | +0.0 | – | complete |
| depth-lwie-3 | LWIE | 17.7 | 9470 | 4.2 | Splash | 63 | 1620 (1618) of 1620 | 0 | +0.0 | – | complete |
| depth-lwie-4 | LWIE | 17.6 | 9470 | 4.2 | LWIE | 63 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |
| depth-splash-4 | Splash | 17.6 | – | – | LWIE | 65 | 1620 (1619) of 1620 | 0 | +0.0 | – | left out: Spent('No new text of code-129k is left after 22. A new folder makes new ones') |
| depth-discarded-lwie-1~2 | LWIE | 17.6 | 9470 | 4.3 | – | 41 | – | – | +0.0 | – | complete |
| depth-splash-4~2 | Splash | 17.6 | 6614 | 5.8 | LWIE | 53 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |

The clock was read during 78% of a counted visit in the median, and 0% in the lowest. For the rest the temperature and the fan decide alone.

**Visits without a steady Mac.** The rule looks at the GPU's clock, which an engine lowers itself when it loads the GPU more. So it could leave out the slow visits of one engine. It left out none in `main` and `depth`.

No request of the comparison carried a seed. The check of independent replies compares the texts.

## Irregular replies

- 4 visits of Splash left out: the Mac was not steady: the GPU reached 100 C; unfinished process.
- 2 visits of Splash left out: the Mac was not steady: the GPU reached 99 C; unfinished process.
- 50 visits of Splash left out: unfinished process.
- LWIE: 6 of 144 replies ended before the limit (D `code-64` 4, T `code-32k` 1, T `code-4k` 1). They count like the others.
- LWIE: 1 of 144 replies have no reasoning (L `code-new` 1). They count like the others.
- Splash: 5 of 144 replies ended before the limit (D `code-64` 2, T `code-32k` 3). They count like the others.
- Splash: 0 of 144 replies have no reasoning.
- Replies that repeat the request, without reasoning as asked, counted apart: 64 of 96 replies ended before the limit and 96 have no reasoning.

Every visit, counted or not, has a line in [visits.tsv](visits.tsv).
