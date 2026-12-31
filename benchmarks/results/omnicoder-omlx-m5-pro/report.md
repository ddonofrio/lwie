# LWIE 0.59.18-beta beside oMLX: Qwen3.5

OmniCoder-9B in 8 bits on a Mac mini with Apple M5 Pro and 24 GiB, macOS 27.2.1 (26B131). 159 processes of LWIE and oMLX 0.8.10.dev1, 2026-12-30 to 2026-12-31, all under the same checks. LWIE has 2 rounds at each point, oMLX 2 to 5, and oMLX with its memory limit raised 1 to 2. Temperature 0, fan at its maximum and the same wait for a cool GPU for both engines. Both answer the same short request before the timed one. Every reply has 1,024 tokens. Each value is the median of its rounds, and its line joins the lowest and the highest.

[Method and differences](method.md) · [Reproduction](reproduce.md) · [Evidence](#evidence) · [LWIE fb37050a](https://github.com/ddonofrio/lwie/commit/fb37050a8a72e28e221bddad1d372e86da663d0d) · [oMLX f3787d13](https://github.com/jundot/omlx/commit/f3787d13)

Each value of oMLX in the charts and in the tables of speed and memory is the better one of its two memory limits. The [method](method.md#the-values-of-omlx) explains them. With MTP the charts show LWIE as an application loads it, with adaptive MTP.

## Generation speed

The last point is a prompt of 125K. The coding prompts accept nearly every draft.

![Generation speed](data/results/figures/generation.png)

[CSV](data/results/figures/generation.csv) · [SVG](data/results/figures/generation.svg)

## Whole request

![Whole request](data/results/figures/request.png)

[CSV](data/results/figures/request.csv) · [SVG](data/results/figures/request.svg)

## Time to first token

![Time to first token](data/results/figures/first-token.png)

[CSV](data/results/figures/first-token.csv) · [SVG](data/results/figures/first-token.svg)

## Full-request speedup

1 is oMLX without MTP, with its default memory limit.

![Full-request speedup](data/results/figures/speedup.png)

[CSV](data/results/figures/speedup.csv) · [SVG](data/results/figures/speedup.svg)

## Memory while the prompt is read, peak

The wired memory of the Mac above its level before the process.

![Memory while the prompt is read, peak](data/results/figures/memory-prompt.png)

[CSV](data/results/figures/memory-prompt.csv) · [SVG](data/results/figures/memory-prompt.svg)

## Memory while the reply is written, peak

![Memory while the reply is written, peak](data/results/figures/memory-reply.png)

[CSV](data/results/figures/memory-reply.csv) · [SVG](data/results/figures/memory-reply.svg)

## Generation speed by kind of text

![Generation speed by kind of text](data/results/figures/texts-generation.png)

[CSV](data/results/figures/texts-generation.csv) · [SVG](data/results/figures/texts-generation.svg)

## One setting alone

The two charts of the front page, with the values of the charts above.

![Generation speed with MTP](data/results/figures/generation-mtp-on.png)

[CSV](data/results/figures/generation-mtp-on.csv) · [SVG](data/results/figures/generation-mtp-on.svg)

![Whole request with MTP](data/results/figures/request-mtp-on.png)

[CSV](data/results/figures/request-mtp-on.csv) · [SVG](data/results/figures/request-mtp-on.svg)

## Speed in numbers

The change is that of LWIE against oMLX. `level` marks points where the ranges of the two engines meet.

**Without MTP**

| Input | LWIE · First token (s) | oMLX · First token (s) | LWIE · Generation (tokens/s) | oMLX · Generation (tokens/s) | LWIE · Whole request (s) | oMLX · Whole request (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 6.06 | 6.33 (-4.3%) | 31.81 | 31.23 (+1.9%) | 38.22 | 39.08 (-2.2%) |
| 20K | 12.52 | 13.27 (-5.7%) | 30.60 | 30.04 (+1.9%) | 45.96 | 47.33 (-2.9%) |
| 30K | 19.62 | 20.89 (-6.1%) | 29.45 | 29.12 (+1.1%) | 54.35 | 56.02 (-3.0%) |
| 40K | 27.39 | 29.29 (-6.5%) | 28.33 | 28.12 (+0.8%) | 63.50 | 65.67 (-3.3%) |
| 50K | 35.71 | 38.40 (-7.0%) | 27.35 | 27.07 (+1.0%) | 73.12 | 76.19 (-4.0%) |
| 60K | 44.88 | 48.25 (-7.0%) | 26.42 | 26.21 (+0.8%) | 83.60 | 87.28 (-4.2%) |
| 70K | 54.36 | 58.84 (-7.6%) | 25.53 | 25.28 (+1.0%) | 94.43 | 99.32 (-4.9%) |
| 80K | 64.61 | 70.13 (-7.9%) | 24.69 | 24.37 (+1.3%) | 106.04 | 112.12 (-5.4%) |
| 90K | 75.59 | 82.28 (-8.1%) | 23.89 | 23.53 (+1.5%) | 118.42 | 125.77 (-5.8%) |
| 100K | 87.37 | 95.08 (-8.1%) | 23.06 | 22.69 (+1.6%) | 131.73 | 140.16 (-6.0%) |
| 110K | 99.65 | 108.62 (-8.3%) | 22.48 | 21.88 (+2.8%) | 145.15 | 155.38 (-6.6%) |
| 125K | 121.10 | 130.42 (-7.1%) | 21.51 | 20.68 (+4.0%) | 168.66 | 179.95 (-6.3%) |

**With MTP, LWIE with adaptive MTP, its default**

| Input | LWIE · First token (s) | oMLX · First token (s) | LWIE · Generation (tokens/s) | oMLX · Generation (tokens/s) | LWIE · Whole request (s) | oMLX · Whole request (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 6.05 | 6.56 (-7.9%) | 131.37 | 97.24 (+35.1%) | 13.83 | 17.09 (-19.1%) |
| 20K | 12.53 | 13.86 (-9.6%) | 127.82 | 88.92 (+43.7%) | 20.54 | 25.37 (-19.1%) |
| 30K | 19.64 | 21.93 (-10.5%) | 123.17 | 80.93 (+52.2%) | 27.94 | 34.57 (-19.2%) |
| 40K | 27.40 | 30.92 (-11.4%) | 120.42 | 73.13 (+64.7%) | 35.90 | 44.91 (-20.1%) |
| 50K | 35.72 | 40.75 (-12.3%) | 117.50 | 67.89 (+73.1%) | 44.43 | 55.83 (-20.4%) |
| 60K | 44.89 | 51.38 (-12.6%) | 114.43 | 63.19 (+81.1%) | 53.83 | 67.63 (-20.4%) |
| 70K | 54.41 | 62.84 (-13.4%) | 112.33 | 58.55 (+91.8%) | 63.52 | 80.73 (-21.3%) |
| 80K | 64.65 | 75.10 (-13.9%) | 107.82 | 54.77 (+96.9%) | 74.13 | 93.78 (-20.9%) |
| 90K | 75.59 | 88.22 (-14.3%) | 106.44 | 51.71 (+105.8%) | 85.20 | 108.00 (-21.1%) |
| 100K | 87.36 | 102.31 (-14.6%) | 104.44 | 49.11 (+112.7%) | 97.16 | 123.19 (-21.1%) |
| 110K | 99.80 | 117.26 (-14.9%) | 103.46 | 46.46 (+122.7%) | 109.69 | 139.28 (-21.2%) |
| 10K prose | 6.04 | 6.56 (-7.9%) | 51.21 | 51.18 (+0.1%) | 26.01 | 26.55 (-2.0%) |
| 10K conversation | 6.04 | 6.56 (-7.9%) | 50.91 | 50.27 (+1.3%) | 26.13 | 26.91 (-2.9%) |
| 125K | 121.25 | 141.19 (-14.1%) | 99.45 | 41.94 (+137.2%) | 131.54 | 165.59 (-20.6%) |

## Memory in numbers

The change is that of LWIE against oMLX. `level` marks points where the ranges of the two engines meet.

**Without MTP**

| Input | LWIE · Memory in the prompt, peak (GiB) | oMLX · Memory in the prompt, peak (GiB) | LWIE · Memory in the reply, peak (GiB) | oMLX · Memory in the reply, peak (GiB) |
| --- | ---: | ---: | ---: | ---: |
| 10K | 12.42 | 10.90 (+14.0%) | 12.51 | 10.17 (+23.0%) |
| 20K | 12.48 | 11.21 (+11.3%) | 12.47 | 11.13 (+12.0%) |
| 30K | 12.50 | 11.52 (+8.5%) | 12.46 | 11.72 (+6.3%) |
| 40K | 12.50 | 11.85 (+5.4%) | 12.50 | 13.05 (-4.2%) |
| 50K | 12.55 | 12.13 (+3.5%) | 12.51 | 12.27 (+1.9%) |
| 60K | 12.54 | 12.45 (+0.7%) | 12.50 | 11.93 (+4.8%, level) |
| 70K | 12.53 | 12.76 (-1.8%) | 12.51 | 11.50 (+8.8%) |
| 80K | 12.54 | 13.15 (-4.6%) | 12.52 | 11.85 (+5.7%) |
| 90K | 12.49 | 13.09 (-4.6%) | 12.47 | 12.19 (+2.3%) |
| 100K | 12.73 | 13.13 (-3.1%) | 12.66 | 12.60 (+0.5%, level) |
| 110K | 12.62 | 13.51 (-6.6%) | 12.53 | 12.94 (-3.2%) |
| 125K | 12.62 | 13.87 (-9.0%) | 12.50 | 13.45 (-7.0%) |

**With MTP, LWIE with adaptive MTP, its default**

| Input | LWIE · Memory in the prompt, peak (GiB) | oMLX · Memory in the prompt, peak (GiB) | LWIE · Memory in the reply, peak (GiB) | oMLX · Memory in the reply, peak (GiB) |
| --- | ---: | ---: | ---: | ---: |
| 10K | 13.34 | 11.61 (+14.8%) | 13.29 | 11.07 (+20.1%) |
| 20K | 13.42 | 11.92 (+12.6%) | 13.34 | 12.09 (+10.4%) |
| 30K | 13.35 | 12.31 (+8.4%) | 13.30 | 13.17 (+1.0%) |
| 40K | 13.43 | 12.75 (+5.3%) | 13.30 | 14.32 (-7.1%) |
| 50K | 13.40 | 13.10 (+2.3%) | 13.37 | 13.71 (-2.5%) |
| 60K | 13.43 | 13.30 (+1.0%) | 13.35 | 13.17 (+1.4%, level) |
| 70K | 13.42 | 13.48 (-0.5%, level) | 13.30 | 13.13 (+1.3%) |
| 80K | 13.44 | 13.60 (-1.2%) | 13.30 | 13.66 (-2.6%) |
| 90K | 13.44 | 13.84 (-2.9%) | 13.31 | 14.11 (-5.7%) |
| 100K | 13.43 | 13.86 (-3.2%) | 13.30 | 14.56 (-8.7%) |
| 110K | 13.49 | 13.63 (-1.0%, level) | 13.32 | 14.18 (-6.1%) |
| 10K prose | 13.32 | 11.59 (+15.0%) | 13.30 | 10.92 (+21.8%) |
| 10K conversation | 13.41 | 11.61 (+15.5%) | 13.41 | 10.92 (+22.8%) |
| 125K | 13.56 | 15.99 (-15.2%) | 13.34 | 15.67 (-14.9%) |

## Points where LWIE does not lead

LWIE sets aside the memory of a context of 131,072 tokens for a prompt of any length, so its use stays nearly level from the shortest prompt to the longest. oMLX's grows with the prompt. So LWIE uses more on short prompts and less on long ones. The largest difference is 2.49 GiB, at 10K conversation, memory in the reply, peak, beside oMLX · adaptive MTP, raised memory limit.

58 of 255 [comparisons](data/results/verdicts.json): 0 of speed and 58 of memory. Here LWIE meets each memory limit of oMLX on its own.

| Input | Metric | LWIE | Rival | LWIE's value | oMLX's value | Result |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 10K | Memory in the prompt, peak | LWIE | oMLX | 12.42 GiB | 10.90 GiB | behind |
| 10K | Memory in the reply, peak | LWIE | oMLX | 12.51 GiB | 10.23 GiB | behind |
| 10K | Memory in the prompt, peak | LWIE | oMLX, raised memory limit | 12.42 GiB | 10.91 GiB | behind |
| 10K | Memory in the reply, peak | LWIE | oMLX, raised memory limit | 12.51 GiB | 10.17 GiB | behind |
| 10K | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.34 GiB | 11.61 GiB | behind |
| 10K | Memory in the reply, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.29 GiB | 11.17 GiB | behind |
| 10K | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP, raised memory limit | 13.34 GiB | 11.67 GiB | behind |
| 10K | Memory in the reply, peak | LWIE · adaptive MTP | oMLX · adaptive MTP, raised memory limit | 13.29 GiB | 11.07 GiB | behind |
| 20K | Memory in the prompt, peak | LWIE | oMLX | 12.48 GiB | 11.21 GiB | behind |
| 20K | Memory in the reply, peak | LWIE | oMLX | 12.47 GiB | 11.13 GiB | behind |
| 20K | Memory in the prompt, peak | LWIE | oMLX, raised memory limit | 12.48 GiB | 11.23 GiB | behind |
| 20K | Memory in the reply, peak | LWIE | oMLX, raised memory limit | 12.47 GiB | 11.31 GiB | behind |
| 20K | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.42 GiB | 12.00 GiB | behind |
| 20K | Memory in the reply, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.34 GiB | 12.09 GiB | behind |
| 20K | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP, raised memory limit | 13.42 GiB | 11.92 GiB | behind |
| 20K | Memory in the reply, peak | LWIE · adaptive MTP | oMLX · adaptive MTP, raised memory limit | 13.34 GiB | 12.14 GiB | behind |
| 30K | Memory in the prompt, peak | LWIE | oMLX | 12.50 GiB | 11.52 GiB | behind |
| 30K | Memory in the reply, peak | LWIE | oMLX | 12.46 GiB | 12.06 GiB | behind |
| 30K | Memory in the prompt, peak | LWIE | oMLX, raised memory limit | 12.50 GiB | 11.55 GiB | behind |
| 30K | Memory in the reply, peak | LWIE | oMLX, raised memory limit | 12.46 GiB | 11.72 GiB | behind |
| 30K | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.35 GiB | 12.31 GiB | behind |
| 30K | Memory in the reply, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.30 GiB | 13.20 GiB | behind |
| 30K | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP, raised memory limit | 13.35 GiB | 12.32 GiB | behind |
| 30K | Memory in the reply, peak | LWIE · adaptive MTP | oMLX · adaptive MTP, raised memory limit | 13.30 GiB | 13.17 GiB | behind |
| 40K | Memory in the prompt, peak | LWIE | oMLX | 12.50 GiB | 11.85 GiB | behind |
| 40K | Memory in the prompt, peak | LWIE | oMLX, raised memory limit | 12.50 GiB | 11.90 GiB | behind |
| 40K | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.43 GiB | 12.75 GiB | behind |
| 40K | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP, raised memory limit | 13.43 GiB | 12.81 GiB | behind |
| 50K | Memory in the prompt, peak | LWIE | oMLX | 12.55 GiB | 12.13 GiB | behind |
| 50K | Memory in the reply, peak | LWIE | oMLX | 12.51 GiB | 12.27 GiB | behind |
| 50K | Memory in the prompt, peak | LWIE | oMLX, raised memory limit | 12.55 GiB | 12.14 GiB | behind |
| 50K | Memory in the reply, peak | LWIE | oMLX, raised memory limit | 12.51 GiB | 12.41 GiB | behind |
| 50K | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.40 GiB | 13.10 GiB | behind |
| 50K | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP, raised memory limit | 13.40 GiB | 13.12 GiB | behind |
| 60K | Memory in the prompt, peak | LWIE | oMLX | 12.54 GiB | 12.45 GiB | behind |
| 60K | Memory in the reply, peak | LWIE | oMLX | 12.50 GiB | 11.93 GiB | level |
| 60K | Memory in the prompt, peak | LWIE | oMLX, raised memory limit | 12.54 GiB | 12.53 GiB | behind |
| 60K | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.43 GiB | 13.30 GiB | behind |
| 60K | Memory in the reply, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.35 GiB | 13.17 GiB | level |
| 70K | Memory in the reply, peak | LWIE | oMLX | 12.51 GiB | 11.50 GiB | behind |
| 70K | Memory in the reply, peak | LWIE | oMLX, raised memory limit | 12.51 GiB | 11.55 GiB | behind |
| 70K | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.42 GiB | 13.48 GiB | level |
| 70K | Memory in the reply, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.30 GiB | 13.41 GiB | level |
| 70K | Memory in the reply, peak | LWIE · adaptive MTP | oMLX · adaptive MTP, raised memory limit | 13.30 GiB | 13.13 GiB | behind |
| 80K | Memory in the reply, peak | LWIE | oMLX | 12.52 GiB | 11.85 GiB | behind |
| 80K | Memory in the reply, peak | LWIE | oMLX, raised memory limit | 12.52 GiB | 11.85 GiB | behind |
| 90K | Memory in the reply, peak | LWIE | oMLX | 12.47 GiB | 12.19 GiB | behind |
| 90K | Memory in the reply, peak | LWIE | oMLX, raised memory limit | 12.47 GiB | 12.27 GiB | behind |
| 100K | Memory in the reply, peak | LWIE | oMLX | 12.66 GiB | 12.60 GiB | level |
| 110K | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.49 GiB | 13.63 GiB | level |
| 10K prose | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.32 GiB | 11.59 GiB | behind |
| 10K prose | Memory in the reply, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.30 GiB | 10.92 GiB | behind |
| 10K prose | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP, raised memory limit | 13.32 GiB | 11.62 GiB | behind |
| 10K prose | Memory in the reply, peak | LWIE · adaptive MTP | oMLX · adaptive MTP, raised memory limit | 13.30 GiB | 11.32 GiB | behind |
| 10K conversation | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.41 GiB | 11.61 GiB | behind |
| 10K conversation | Memory in the reply, peak | LWIE · adaptive MTP | oMLX · adaptive MTP | 13.41 GiB | 10.97 GiB | behind |
| 10K conversation | Memory in the prompt, peak | LWIE · adaptive MTP | oMLX · adaptive MTP, raised memory limit | 13.41 GiB | 11.62 GiB | behind |
| 10K conversation | Memory in the reply, peak | LWIE · adaptive MTP | oMLX · adaptive MTP, raised memory limit | 13.41 GiB | 10.92 GiB | behind |

## oMLX's memory limit

How often oMLX's log says that it made its prompt blocks smaller, and how many blocks ran above its limit, in each round.

| Input | Arm | Blocks made smaller | Blocks above the limit |
| --- | --- | ---: | ---: |
| 60K | oMLX · adaptive MTP | 1 and 1 | 0 and 0 |
| 70K | oMLX · adaptive MTP | 1 and 1 | 0 and 0 |
| 80K | oMLX · adaptive MTP | 1 and 1 | 0 and 2 |
| 90K | oMLX | 1 and 0 | 0 and 0 |
| 90K | oMLX · adaptive MTP | 1 and 1 | 47 and 0 |
| 100K | oMLX | 1 and 1 | 0 and 0 |
| 100K | oMLX · adaptive MTP | 1 and 1 | 201 and 176 |
| 110K | oMLX | 1 and 1 | 0 and 0 |
| 110K | oMLX · adaptive MTP | 1 and 1 | 622 and 284 |
| 125K | oMLX | 1 and 1 | 112 and 72 |
| 125K | oMLX · adaptive MTP | 1 and 1 | 2547 and 1443 |
| 125K | oMLX · adaptive MTP, raised memory limit | 1 and 0 | 0 and 0 |

## Replies

The replies of both engines are compared as text, in every round, with the stock reply of the first study, which exists for every prompt but the one of 125K. These differ: 10K prose, oMLX · adaptive MTP; 10K prose, oMLX · adaptive MTP, raised memory limit; 10K conversation, LWIE · adaptive MTP; 10K conversation, oMLX · adaptive MTP; 10K conversation, oMLX · adaptive MTP, raised memory limit.

oMLX's own replies to one prompt differ among its forms or rounds at 10K conversation (3 texts), 10K prose (3 texts).

## Repeatability

The distance between the lowest and the highest round of a point, where it has more than one.

| Engine | Metric | Points | Median | Largest | Largest at |
| --- | --- | ---: | ---: | ---: | ---: |
| LWIE | Whole request | 26 | 0.1% | 0.2% | LWIE, 100K |
| LWIE | First token | 26 | 0.1% | 0.3% | LWIE, 10K |
| LWIE | Generation | 26 | 0.1% | 1.0% | LWIE · adaptive MTP, 50K |
| LWIE | Memory in the prompt, peak | 26 | 0.2% | 2.9% | LWIE, 100K |
| LWIE | Memory in the reply, peak | 26 | 0.1% | 2.3% | LWIE, 100K |
| oMLX | Whole request | 36 | 0.2% | 11.5% | oMLX · adaptive MTP, 110K |
| oMLX | First token | 36 | 0.1% | 13.5% | oMLX · adaptive MTP, 110K |
| oMLX | Generation | 36 | 0.2% | 4.9% | oMLX · adaptive MTP, raised memory limit, 70K |
| oMLX | Memory in the prompt, peak | 36 | 0.4% | 7.2% | oMLX · adaptive MTP, 110K |
| oMLX | Memory in the reply, peak | 36 | 0.8% | 13.5% | oMLX, 60K |

## The machine

High Power mode, fan at its maximum for every engine. Lowest and highest value over the accepted requests.

| Engine | Requests | GPU at the start (°C) | GPU clock (MHz) | Covered by the clock | Hottest GPU (°C) | Slowest fan (rpm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LWIE | 52 | 54 to 65 | 1,619 to 1,620 | 87% to 99% | 84 to 94 | 4,890 to 4,896 |
| oMLX | 107 | 28 to 65 | 1,618 to 1,620 | 85% to 99% | 83 to 95 | 4,889 to 4,895 |

The Mac wrote memory to its disk in 26 of the counted processes.

## Refused processes

None.

## Evidence

The Mac built `887809e8`, whose tree equals `fb37050a` in main.

- [Summary](data/results/summary.json), [every value](data/results/cells.csv) and [every comparison](data/results/verdicts.json)
- [Records of every process](data/evidence/volumes.json), with the state of the machine and the memory samples, and [checksums](data/SHA256SUMS)
