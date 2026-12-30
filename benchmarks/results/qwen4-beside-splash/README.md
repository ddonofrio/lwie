# LWIE and Splash on Qwen4-35B-A3B

**What was measured.** LWIE 0.58.1-alpha, commit [`b2469a754a26daabd43c5bb3aa6306a12029f484`](https://github.com/ddonofrio/lwie/tree/b2469a754a26daabd43c5bb3aa6306a12029f484) with its default settings, and Splash 1.9.1 at `4250b866`, both with Qwen4-35B-A3B UD-IQ4_XS, one request at a time, on a Mac mini with M5 Pro and 24 GB, on 28 December 2026. LWIE guesses with incoai's DFlash2 draft and Splash with the draft of its own launch. [The steady testbed](../../steady.md) watched the clock, with the fan at its maximum.

**The code.** Every figure is of commit `b2469a75`, which has the same files as `main` at [`8db3e809`](https://github.com/ddonofrio/lwie/tree/8db3e809c767b1adf7c0e154cfa79a65cb3ce1a5). Only the second turns are of `7fdbea4a8`, whose code is that of `main` at [`834964f1`](https://github.com/ddonofrio/lwie/tree/834964f18e8603a1e7fc1b2a5b370a2e8ca56f46). This later commit only changes which tokens of a prompt LWIE reuses, so the other points should not move. That is a reading of the code and not a measurement.

**Replies behind each point.** Each engine made them in four processes, in mirrored order: 8 up to 4,000 tokens, on the short prompts and on the rewritten texts, and 4 at 32,000, 100,000 and 129,000. The second turn has 8 at 4,000 tokens and 4 at 32,000.

**Memory.** LWIE's peak is 0.81 to 0.96 GB above Splash's on short prompts, 0.90 at 4,000 tokens, 0.99 at 32,000 and 0.39 at 100,000, and 0.06 GB below it at 129,000.

**Fidelity was not measured again.** [The series before](../qwen4-m5-pro/README.md) scored commit `0e2ab156`, which passed. By the code, what was turned on since then keeps the bits of the target model.

**This short series decides no acceptance.** It has 4 to 8 replies for each point, and the fidelity of this build was not scored. By its own answer LWIE ran with `prefix_snapshots` 1, the copies that it keeps of a prompt's state. Every process of LWIE starts without a file of expert uses, as for a new user.

| Goal | Result | What decided it |
| --- | --- | --- |
| Speed | **not decided** | `code`: LWIE higher, +51.0 (+43.5 to +66.7) tokens/s<br>`code-new`: LWIE higher, +70.0 (+25.6 to +134.1) tokens/s<br>`prose`: LWIE higher, +30.6 (+26.2 to +35.3) tokens/s<br>`prose-new`: LWIE higher, +45.2 (+38.3 to +50.2) tokens/s |
| Fidelity | **not decided** | not run again in this series |
| Memory | **not decided** | Short: highest of 72 visits 19.11 GB<br>4,000 tokens: highest of 24 visits 18.87 GB<br>32,000 tokens: highest of 12 visits 19.12 GB<br>100,000 tokens: highest of 4 visits 19.39 GB<br>129,000 tokens: highest of 4 visits 19.29 GB<br>swap, LWIE: grew in 4 of 17 processes, at most +0.6 MiB over the state before the start<br>swap, Splash: grew in 0 of 18 processes, at most +0.0 MiB over the state before the start. It decides nothing |

## How to read the figures

A cell gives the median over the visits, their range in parentheses and their number. A difference is the median of LWIE less that of Splash, with a 95% interval in parentheses.
The interval holds that of a bootstrap over processes and then visits, and that of Student's t over the medians of the processes. Each process of LWIE is paired with its neighbor of Splash, and both methods follow the differences of the pairs. In `depth` the two share their place in the order and the length of the text, to three tokens, and not the text. "What it shows" names an engine only if the interval leaves zero out. Everything else is "no difference shown", whatever the medians say.

## Generation rate

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| L `code` | 157.4 (149.8–174.5), 8 | 106.4 (102.7–114.2), 8 | +51.0 (+43.5 to +66.7), +48.0% | LWIE higher |
| L `code-new` | 188.2 (168.4–276.7), 8 | 118.3 (112.2–152.3), 8 | +70.0 (+25.6 to +134.1), +59.1% | LWIE higher |
| L `prose` | 134.2 (130.8–138.8), 8 | 103.6 (100.1–108.7), 8 | +30.6 (+26.2 to +35.3), +29.6% | LWIE higher |
| L `prose-new` | 149.7 (145.1–155.2), 8 | 104.5 (101.0–110.4), 8 | +45.2 (+38.3 to +50.2), +43.2% | LWIE higher |
| G `code` | 164.9 (159.8–172.7), 8 | 120.7 (115.8–141.5), 8 | +44.2 (+35.6 to +49.0), +36.7% | LWIE higher |
| G `code-new` | 192.8 (191.8–193.4), 8 | 127.4 (120.8–132.5), 8 | +65.4 (+61.2 to +69.4), +51.4% | LWIE higher |
| G `prose` | 135.0 (131.8–138.0), 8 | 108.4 (104.0–115.7), 8 | +26.6 (+20.4 to +30.8), +24.6% | LWIE higher |
| G `prose-new` | 151.6 (147.7–156.7), 8 | 114.6 (104.3–119.9), 8 | +36.9 (+28.2 to +46.5), +32.2% | LWIE higher |

The rate divides N − 1 tokens by the time from the first to the last emission, at the client, for both engines.

### Noise

| Series and prompt | Engine | Medians of the processes, in order | 95% interval |
| --- | --- | --- | --- |
| L `code` | LWIE | 156.4, 165.9, 156.2, 163.4 | 153.5–172.8 |
| L `code` | Splash | 106.6, 110.6, 109.4, 104.2 | 103.1–113.2 |
| L `code-new` | LWIE | 217.2, 184.4, 191.3, 222.5 | 176.4–249.9 |
| L `code-new` | Splash | 118.3, 125.8, 150.2, 113.9 | 101.3–152.8 |
| L `prose` | LWIE | 132.3, 132.9, 136.1, 135.6 | 131.1–137.3 |
| L `prose` | Splash | 103.6, 105.3, 103.1, 103.8 | 100.3–107.4 |
| L `prose-new` | LWIE | 149.0, 146.2, 151.8, 151.5 | 145.5–153.8 |
| L `prose-new` | Splash | 104.6, 106.8, 103.8, 105.7 | 101.5–108.4 |
| G `code` | LWIE | 161.8, 164.7, 164.2, 169.4 | 159.9–170.1 |
| G `code` | Splash | 120.6, 123.4, 116.1, 131.1 | 112.8–132.8 |
| G `code-new` | LWIE | 192.5, 192.6, 192.8, 192.6 | 191.8–193.4 |
| G `code-new` | Splash | 126.7, 127.0, 126.9, 128.1 | 123.0–131.0 |
| G `prose` | LWIE | 135.7, 135.9, 135.0, 132.4 | 132.2–137.3 |
| G `prose` | Splash | 109.8, 108.4, 107.0, 111.5 | 106.1–112.3 |
| G `prose-new` | LWIE | 154.7, 147.9, 151.0, 153.3 | 147.0–156.5 |
| G `prose-new` | Splash | 109.5, 115.3, 113.1, 119.7 | 107.6–121.2 |

## Latency

**First token, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| L `code` | 0.137 (0.119–0.159), 8 | 0.510 (0.416–0.537), 8 | -0.373 (-0.406 to -0.286), -73.1% | LWIE faster |
| L `code-new` | 0.115 (0.112–0.139), 8 | 0.518 (0.479–0.584), 8 | -0.403 (-0.435 to -0.383), -77.8% | LWIE faster |
| L `prose` | 0.116 (0.113–0.121), 8 | 0.351 (0.274–0.435), 8 | -0.235 (-0.289 to -0.176), -66.8% | LWIE faster |
| L `prose-new` | 0.109 (0.106–0.111), 8 | 0.511 (0.469–0.606), 8 | -0.402 (-0.492 to -0.362), -78.7% | LWIE faster |
| G `code` | 0.122 (0.116–0.131), 8 | 0.542 (0.501–0.622), 8 | -0.420 (-0.472 to -0.374), -77.4% | LWIE faster |
| G `code-new` | 0.113 (0.108–0.118), 8 | 0.504 (0.474–0.583), 8 | -0.391 (-0.438 to -0.365), -77.5% | LWIE faster |
| G `prose` | 0.119 (0.111–0.121), 8 | 0.527 (0.498–0.576), 8 | -0.408 (-0.451 to -0.389), -77.4% | LWIE faster |
| G `prose-new` | 0.130 (0.122–0.134), 8 | 0.582 (0.555–0.673), 8 | -0.452 (-0.541 to -0.406), -77.7% | LWIE faster |

**Request, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| L `code` | 6.62 (6.02–6.98), 8 | 10.11 (9.48–10.44), 8 | -3.49 (-4.11 to -2.89), -34.5% | LWIE faster |
| L `code-new` | 5.55 (3.84–6.19), 8 | 9.15 (7.23–9.63), 8 | -3.60 (-5.35 to -1.48), -39.4% | LWIE faster |
| L `prose` | 7.74 (7.49–7.94), 8 | 10.19 (9.85–10.52), 8 | -2.45 (-2.84 to -2.16), -24.0% | LWIE faster |
| L `prose-new` | 6.95 (6.70–7.16), 8 | 10.28 (9.87–10.60), 8 | -3.34 (-3.66 to -2.94), -32.5% | LWIE faster |
| G `code` | 6.33 (6.05–6.53), 8 | 9.00 (7.75–9.42), 8 | -2.67 (-3.12 to -2.04), -29.7% | LWIE faster |
| G `code-new` | 5.42 (5.40–5.45), 8 | 8.52 (8.23–8.94), 8 | -3.10 (-3.42 to -2.88), -36.4% | LWIE faster |
| G `prose` | 7.70 (7.54–7.88), 8 | 9.97 (9.37–10.40), 8 | -2.28 (-2.57 to -1.84), -22.9% | LWIE faster |
| G `prose-new` | 6.88 (6.66–7.06), 8 | 9.49 (9.13–10.39), 8 | -2.61 (-3.31 to -2.06), -27.5% | LWIE faster |

A request on a new text is timed for 1,024 tokens in both engines. If its reply ended before, its time is computed: the first token, and the rest at the measured rate. That holds for 2 of 376 replies.

## Prompts by length

- `code-64`, first token: **LWIE is faster**, 0.111 against 0.582.
- `code-64`, generation rate: **LWIE is faster**, 162.4 against 125.2.
- `code-256`, first token: **LWIE is faster**, 0.196 against 0.666.
- `code-256`, generation rate: **LWIE is faster**, 182.5 against 130.9.
- `code-1k`, first token: **LWIE is faster**, 0.449 against 0.952.
- `code-1k`, generation rate: **LWIE is faster**, 238.5 against 137.1.
- `code-4k`, first token: LWIE's median is not worse, and the visits show no difference, 1.473 against 1.511.
- `code-4k`, generation rate: **LWIE is faster**, 182.2 against 125.4.
- `code-32k`, first token: **LWIE is faster**, 11.325 against 11.800.
- `code-32k`, generation rate: **LWIE is faster**, 151.3 against 115.4.
- `code-100k`, first token: LWIE's median is not worse, and the visits show no difference, 36.941 against 37.115.
- `code-100k`, generation rate: **LWIE is faster**, 129.2 against 112.1.
- `code-129k`, first token: LWIE's median is not worse, and the visits show no difference, 48.285 against 48.941.
- `code-129k`, generation rate: **LWIE is faster**, 129.6 against 106.4.

**Tokens/s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| G `code` | 166.1 (163.7–176.7), 8 | 120.1 (109.7–126.3), 8 | +45.9 (+37.1 to +58.9), +38.2% | LWIE higher |
| D `code-64` | 162.4 (158.1–172.7), 8 | 125.2 (120.5–131.0), 8 | +37.2 (+31.6 to +44.1), +29.7% | LWIE higher |
| D `code-256` | 182.5 (154.2–227.8), 8 | 130.9 (108.8–171.6), 8 | +51.6 (+31.2 to +82.5), +39.4% | LWIE higher |
| D `code-1k` | 238.5 (182.0–368.6), 8 | 137.1 (124.0–158.7), 8 | +101.4 (+38.8 to +174.2), +73.9% | LWIE higher |
| D `code-4k` | 182.2 (152.0–268.8), 8 | 125.4 (113.2–134.7), 8 | +56.8 (+17.9 to +114.6), +45.3% | LWIE higher |
| D `code-32k` | 151.3 (142.4–173.2), 4 | 115.4 (111.0–117.3), 4 | +35.9 (+19.7 to +59.8), +31.1% | LWIE higher |
| D `code-100k` | 129.2 (118.9–144.5), 4 | 112.1 (102.1–119.3), 4 | +17.1 (+3.1 to +35.0), +15.2% | LWIE higher |
| D `code-129k` | 129.6 (118.8–136.1), 4 | 106.4 (101.3–119.2), 4 | +23.3 (+13.3 to +27.1), +21.9% | LWIE higher |
| T `code-4k` | 163.1 (137.1–175.9), 8 | 112.1 (102.4–124.7), 8 | +51.0 (+26.9 to +65.3), +45.5% | LWIE higher |
| T `code-32k` | 155.7 (129.3–166.9), 4 | 109.0 (107.2–127.9), 4 | +46.7 (+10.3 to +66.9), +42.9% | LWIE higher |

**First token, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| G `code` | 0.109 (0.097–0.113), 8 | 0.429 (0.369–0.505), 8 | -0.320 (-0.385 to -0.280), -74.7% | LWIE faster |
| D `code-64` | 0.111 (0.107–0.116), 8 | 0.582 (0.468–0.647), 8 | -0.471 (-0.555 to -0.373), -81.0% | LWIE faster |
| D `code-256` | 0.196 (0.187–0.207), 8 | 0.666 (0.634–0.680), 8 | -0.470 (-0.484 to -0.447), -70.6% | LWIE faster |
| D `code-1k` | 0.449 (0.425–0.467), 8 | 0.952 (0.924–0.977), 8 | -0.504 (-0.536 to -0.474), -52.9% | LWIE faster |
| D `code-4k` | 1.473 (1.460–1.536), 8 | 1.511 (1.468–1.550), 8 | -0.038 (-0.069 to +0.001), -2.5% | no difference shown |
| D `code-32k` | 11.325 (11.296–11.421), 4 | 11.800 (11.738–11.862), 4 | -0.476 (-0.520 to -0.397), -4.0% | LWIE faster |
| D `code-100k` | 36.941 (36.879–37.043), 4 | 37.115 (36.993–37.128), 4 | -0.174 (-0.350 to +0.076), -0.5% | no difference shown |
| D `code-129k` | 48.285 (48.224–48.394), 4 | 48.941 (48.656–49.874), 4 | -0.657 (-1.749 to +0.136), -1.3% | no difference shown |
| T `code-4k` | 0.103 (0.095–0.485), 8 | 0.206 (0.108–0.234), 8 | -0.103 (-0.161 to +0.079), -50.1% | no difference shown |
| T `code-32k` | 0.102 (0.100–0.105), 4 | 0.247 (0.223–0.300), 4 | -0.145 (-0.207 to -0.097), -58.7% | LWIE faster |

**Request, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| G `code` | 6.27 (5.89–6.36), 8 | 8.95 (8.50–9.78), 8 | -2.68 (-3.39 to -2.16), -29.9% | LWIE faster |
| D `code-64` | 6.41 (6.03–6.58), 8 | 8.76 (8.28–9.10), 8 | -2.35 (-2.60 to -2.07), -26.8% | LWIE faster |
| D `code-256` | 5.80 (4.69–6.84), 8 | 8.47 (6.64–10.06), 8 | -2.67 (-4.04 to -1.94), -31.5% | LWIE faster |
| D `code-1k` | 4.76 (3.22–6.06), 8 | 8.42 (7.40–9.18), 8 | -3.66 (-4.52 to -2.71), -43.5% | LWIE faster |
| D `code-4k` | 7.10 (5.34–8.22), 8 | 9.66 (9.14–10.55), 8 | -2.56 (-4.01 to -1.48), -26.5% | LWIE faster |
| D `code-32k` | 18.06 (17.33–18.53), 4 | 20.66 (20.58–20.96), 4 | -2.60 (-3.52 to -1.93), -12.6% | LWIE faster |
| D `code-100k` | 44.86 (43.96–45.64), 4 | 46.19 (45.68–47.15), 4 | -1.33 (-2.78 to -0.16), -2.9% | LWIE faster |
| D `code-129k` | 56.12 (55.91–56.95), 4 | 58.89 (57.24–59.31), 4 | -2.77 (-3.54 to -1.08), -4.7% | LWIE faster |
| T `code-4k` | 1.70 (1.25–2.07), 8 | 2.49 (2.22–2.67), 8 | -0.79 (-1.01 to -0.47), -31.7% | LWIE faster |
| T `code-32k` | 1.74 (1.26–2.07), 4 | 2.55 (2.23–2.65), 4 | -0.81 (-1.46 to -0.12), -31.8% | LWIE faster |

**First token of the first long prompt after a load, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| D `code-32k` | 11.282 (11.122–11.418), 4 | 12.620 (12.252–13.014), 4 | -1.338 (-1.967 to -0.734), -10.6% | LWIE faster |

Each process begins with this visit. It is what a user gets on the first long prompt, takes longer than the later ones even at a steady clock, and is in no other table.

**The second turn (T)**

It sends the first turn again with its whole reply and a short request. An engine reads what it did not keep.

**The second turns come from a run of their own**, with both engines, on LWIE 0.58.2-alpha, `main` at [`834964f1`](https://github.com/ddonofrio/lwie/commit/834964f18e8603a1e7fc1b2a5b370a2e8ca56f46). They were repeated because one of LWIE's twelve in the series was slow (0.49 s): its reply came back as text, split into other tokens than the model wrote, and LWIE read it again. That commit repairs this. Splash had two slow ones in the series (0.68 and 0.81 s) and none in the repeat. In the repeat one of LWIE's twelve was still slow (0.49 s): its reply ended in spaces, which the chat template removes, so the text was no longer the same. The second turns of the series stay in [all tables](README.md).

| First turn | Engine | Tokens of the prompt | Not read again | First token, s |
| --- | --- | --- | --- | --- |
| `code-4k` | LWIE | 5,047 (5,045–5,047), 8 | 5,023 (3,968–5,023), 8 | 0.103 (0.095–0.485), 8 |
| `code-4k` | Splash | 5,047 (5,047–5,047), 8 | 5,024 (4,992–5,024), 8 | 0.206 (0.108–0.234), 8 |
| `code-32k` | LWIE | 33,046 (33,046–33,047), 4 | 33,022 (33,022–33,023), 4 | 0.102 (0.100–0.105), 4 |
| `code-32k` | Splash | 33,047 (33,047–33,047), 4 | 33,008 (32,992–33,024), 4 | 0.247 (0.223–0.300), 4 |

**The second turn in the series itself, before the repeat**

| First turn | Engine | Tokens of the prompt | Not read again | First token, s |
| --- | --- | --- | --- | --- |
| `code-4k` | LWIE | 5,047 (5,046–5,047), 8 | 5,023 (3,968–5,023), 8 | 0.101 (0.098–0.491), 8 |
| `code-4k` | Splash | 5,047 (5,046–5,047), 8 | 4,992 (3,968–5,024), 8 | 0.208 (0.142–0.684), 8 |
| `code-32k` | LWIE | 33,047 (33,047–33,047), 4 | 33,023 (33,023–33,023), 4 | 0.105 (0.101–0.108), 4 |
| `code-32k` | Splash | 33,047 (33,047–33,047), 4 | 32,992 (31,968–32,992), 4 | 0.290 (0.266–0.808), 4 |

A long prompt slower than Splash's does not fail the version. The `code` row is the short prompt in the same processes. LWIE runs with its default settings.

## Memory

| Request | LWIE, GB | Splash, GB | LWIE's highest less the ceiling | LWIE's highest less Splash's highest |
| --- | --- | --- | --- | --- |
| Short | 18.83 (18.82–19.11), 72 | 17.89 (17.77–18.63), 72 | -0.92 | +0.48 |
| 4,000 tokens | 18.84 (18.84–18.87), 24 | 17.95 (17.86–18.25), 24 | -1.16 | +0.62 |
| 32,000 tokens | 19.11 (19.11–19.12), 12 | 18.13 (18.11–18.33), 12 | -0.91 | +0.80 |
| 100,000 tokens | 19.24 (19.24–19.39), 4 | 18.85 (18.85–18.86), 4 | -0.64 | +0.53 |
| 129,000 tokens | 19.24 (19.24–19.29), 4 | 19.30 (19.29–19.31), 4 | -0.74 | -0.02 |

The ceiling is 20.03 GB and holds for the highest visit. Each figure is the median peak of the visits, with the lowest and the highest and their number. The last column decides nothing.

## Fidelity

Not measured.

## Replies that repeat the request

Three requests give a text and ask for it again with a small change: a file of code (`edit`), a longer one (`edit-long`) and prose (`edit-prose`). Reasoning is off. E has temperature 1.0, top-p 0.95, top-k 20 and EG temperature 0. An engine can guess the next tokens from the text of the request here, at almost no cost. Splash does so in every such request, and no option turns it off. **These figures stand apart.** They hold for replies that repeat their request and for no others. They are in no other table, and the acceptance does not use them.

Visits to each request: LWIE 8 in 4 processes, Splash as launched 8 in 4 processes.

**Tokens/s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| E `edit` | 447.5 (410.6–485.6), 8 | 194.1 (190.4–201.4), 8 | +253.5 (+214.7 to +288.2), +130.6% | LWIE higher |
| E `edit-long` | 467.8 (444.6–481.3), 8 | 193.7 (190.9–196.4), 8 | +274.1 (+260.9 to +286.9), +141.5% | LWIE higher |
| E `edit-prose` | 428.2 (417.4–451.4), 8 | 216.9 (205.5–221.8), 8 | +211.4 (+201.0 to +227.0), +97.5% | LWIE higher |
| EG `edit` | 475.6 (473.2–477.3), 8 | 201.7 (198.4–204.2), 8 | +273.9 (+271.6 to +275.4), +135.8% | LWIE higher |
| EG `edit-long` | 478.8 (472.9–480.4), 8 | 198.5 (196.9–199.9), 8 | +280.2 (+274.4 to +283.2), +141.1% | LWIE higher |
| EG `edit-prose` | 418.0 (415.3–425.4), 8 | 223.5 (220.4–227.0), 8 | +194.5 (+190.8 to +200.0), +87.0% | LWIE higher |

**First token, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| E `edit` | 0.377 (0.365–0.395), 8 | 0.905 (0.833–0.940), 8 | -0.528 (-0.563 to -0.484), -58.3% | LWIE faster |
| E `edit-long` | 0.483 (0.448–0.521), 8 | 1.002 (0.980–1.023), 8 | -0.519 (-0.569 to -0.468), -51.8% | LWIE faster |
| E `edit-prose` | 0.272 (0.262–0.290), 8 | 0.802 (0.747–0.822), 8 | -0.530 (-0.550 to -0.486), -66.0% | LWIE faster |
| EG `edit` | 0.365 (0.348–0.379), 8 | 0.883 (0.868–0.892), 8 | -0.518 (-0.536 to -0.500), -58.6% | LWIE faster |
| EG `edit-long` | 0.455 (0.452–0.464), 8 | 0.968 (0.953–0.976), 8 | -0.512 (-0.520 to -0.500), -52.9% | LWIE faster |
| EG `edit-prose` | 0.272 (0.268–0.278), 8 | 0.819 (0.779–0.825), 8 | -0.546 (-0.564 to -0.515), -66.7% | LWIE faster |

**Request, s**

| Series and prompt | LWIE | Splash | LWIE less Splash | What it shows |
| --- | --- | --- | --- | --- |
| E `edit` | 1.73 (1.61–1.88), 8 | 4.03 (3.88–4.10), 8 | -2.29 (-2.43 to -2.08), -56.9% | LWIE faster |
| E `edit-long` | 2.67 (2.57–2.82), 8 | 6.28 (6.23–6.38), 8 | -3.61 (-3.76 to -3.49), -57.5% | LWIE faster |
| E `edit-prose` | 1.28 (1.22–1.31), 8 | 2.79 (2.70–2.91), 8 | -1.51 (-1.58 to -1.43), -54.0% | LWIE faster |
| EG `edit` | 1.64 (1.62–1.64), 8 | 3.88 (3.85–3.93), 8 | -2.24 (-2.26 to -2.21), -57.8% | LWIE faster |
| EG `edit-long` | 2.60 (2.58–2.62), 8 | 6.12 (6.08–6.16), 8 | -3.53 (-3.57 to -3.48), -57.6% | LWIE faster |
| EG `edit-prose` | 1.30 (1.29–1.31), 8 | 2.74 (2.67–2.76), 8 | -1.44 (-1.46 to -1.41), -52.6% | LWIE faster |

Median tokens of a reply, LWIE and Splash: E `edit` 605 and 608, E `edit-long` 1,024 and 1,024, E `edit-prose` 431 and 431, EG `edit` 605 and 605, EG `edit-long` 1,024 and 1,024, EG `edit-prose` 431 and 431. A reply ends where the text does, so a request's time depends on its length too.

## Conditions

| Process | Engine | Free disk, GiB | Expert slots | Load, s | Starts after | GPU at the start, °C | GPU clock, MHz: mean (lowest) | Visits not steady | Swap over the state before, MiB | Independent replies | State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| depth-discarded-splash-1 | Splash | 17.4 | 6614 | 7.1 | – | 30 | – | – | +0.0 | passed | complete |
| depth-splash-1 | Splash | 17.3 | 6614 | 5.8 | Splash | 40 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |
| depth-lwie-1 | LWIE | 17.3 | 9470 | 9.9 | Splash | 55 | 1620 (1619) of 1620 | 0 | +0.0 | passed | complete |
| depth-discarded-lwie-1 | LWIE | 17.3 | 9470 | 4.2 | – | 40 | – | – | +0.0 | – | complete |
| depth-lwie-2 | LWIE | 17.3 | 9470 | 4.0 | LWIE | 53 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| depth-splash-2 | Splash | 17.3 | 6614 | 5.8 | LWIE | 62 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |
| depth-splash-3 | Splash | 17.3 | 6614 | 5.5 | Splash | 58 | 1620 (1618) of 1620 | 0 | +0.0 | – | complete |
| depth-lwie-3 | LWIE | 17.3 | 9470 | 4.1 | Splash | 64 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| depth-lwie-4 | LWIE | 17.3 | 9470 | 4.0 | LWIE | 62 | 1620 (1620) of 1620 | 0 | +0.1 | – | complete |
| depth-splash-4 | Splash | 17.3 | 6614 | 5.8 | LWIE | 60 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |
| main-splash-1 | Splash | 17.3 | 6614 | 5.8 | Splash | 62 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| main-lwie-1 | LWIE | 17.3 | 9470 | 4.1 | Splash | 55 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| main-lwie-2 | LWIE | 17.3 | 9470 | 4.0 | LWIE | 56 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| main-splash-2 | Splash | 17.3 | 6614 | 5.8 | LWIE | 57 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |
| main-splash-3 | Splash | 17.3 | 6614 | 5.9 | Splash | 53 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| main-lwie-3 | LWIE | 17.3 | 9470 | 4.1 | Splash | 52 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| main-lwie-4 | LWIE | 17.3 | 9470 | 4.0 | LWIE | 57 | 1620 (1620) of 1620 | 0 | +0.2 | – | complete |
| main-splash-4 | Splash | 17.3 | 6614 | 5.8 | LWIE | 56 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-1 | Splash | 17.3 | 6614 | 5.5 | Splash | 53 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-1 | LWIE | 17.3 | 9470 | 4.1 | Splash | 47 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-2 | LWIE | 17.3 | 9470 | 4.0 | LWIE | 50 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-2 | Splash | 17.3 | 6614 | 5.8 | LWIE | 47 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-3 | Splash | 17.3 | 6614 | 5.5 | Splash | 45 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |
| repeat-lwie-3 | LWIE | 17.3 | 9470 | 4.1 | Splash | 44 | 1620 (1620) of 1620 | 0 | +0.1 | – | complete |
| repeat-lwie-4 | LWIE | 17.3 | 9470 | 4.0 | LWIE | 48 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| repeat-splash-4 | Splash | 17.3 | 6614 | 5.9 | LWIE | 49 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| depth-turns-discarded-splash-1 | Splash | 16.9 | 6614 | 5.8 | – | 43 | – | – | +0.0 | passed | complete |
| depth-turns-splash-1 | Splash | 16.9 | 6614 | 5.5 | Splash | 53 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |
| depth-turns-lwie-1 | LWIE | 16.9 | 9470 | 10.4 | Splash | 54 | 1620 (1620) of 1620 | 0 | +0.6 | passed | complete |
| depth-turns-lwie-2 | LWIE | 16.9 | 9470 | 4.1 | LWIE | 57 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| depth-turns-splash-2 | Splash | 16.9 | 6614 | 5.8 | LWIE | 60 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |
| depth-turns-splash-3 | Splash | 16.9 | 6614 | 5.5 | Splash | 59 | 1620 (1619) of 1620 | 0 | +0.0 | – | complete |
| depth-turns-lwie-3 | LWIE | 16.9 | 9470 | 4.1 | Splash | 55 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| depth-turns-lwie-4 | LWIE | 16.9 | 9470 | 4.0 | LWIE | 57 | 1620 (1620) of 1620 | 0 | +0.0 | – | complete |
| depth-turns-splash-4 | Splash | 16.9 | 6614 | 5.8 | LWIE | 60 | 1620 (1618) of 1620 | 0 | +0.0 | – | complete |

The clock was read during 77% of a counted visit in the median, and 0% in the lowest. For the rest the temperature and the fan decide alone.

**Visits without a steady Mac.** The rule looks at the GPU's clock, which an engine lowers itself when it loads the GPU more. So it could leave out the slow visits of one engine. It left out none in `main` and `depth`.

No request of the comparison carried a seed. The check of independent replies compares the texts.

## Irregular replies

- No visit is left out.
- LWIE: 2 of 140 replies ended before the limit (T `code-32k` 1, T `code-4k` 1). They count like the others.
- LWIE: 1 of 140 replies have no reasoning (L `code-new` 1). They count like the others.
- Splash: 5 of 140 replies ended before the limit (D `code-64` 2, T `code-32k` 1, T, first `code-32k` 1, T, first `code-4k` 1). They count like the others.
- Splash: 0 of 140 replies have no reasoning.
- Replies that repeat the request, without reasoning as asked, counted apart: 64 of 96 replies ended before the limit and 96 have no reasoning.

Every visit, counted or not, has a line in [visits.tsv](visits.tsv).
