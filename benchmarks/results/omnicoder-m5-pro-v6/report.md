# LWIE 0.59.18-beta beside llama.cpp: Qwen3.5

OmniCoder-9B Q8_0 on a Mac mini with Apple M5 Pro and 24 GiB, macOS 27.2.1 (26B131). 205 processes, 2026-12-30 to 2026-12-31: 2 rounds of LWIE and 3 of llama.cpp, whose first two are those of the [fourth study](../omnicoder-m5-pro-v5/report.md). Temperature 0, fan at its maximum and the same wait for a cool GPU for both engines. Every reply has 1,024 tokens. Each value is the median of its rounds, and its line joins the lowest and the highest.

[Method](method.md) · [Reproduction](reproduce.md) · [Evidence](#evidence) · [LWIE fb37050a](https://github.com/ddonofrio/lwie/commit/fb37050a8a72e28e221bddad1d372e86da663d0d) · [llama.cpp 7b923e60](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf)

**The names in the charts.** MTP is multi-token prediction: an engine guesses the next tokens, called drafts, and checks them in one pass.

| Name | What runs |
| --- | --- |
| llama.cpp, LWIE | Each engine without MTP |
| llama.cpp · MTP, 4 drafts | llama.cpp with four drafts in each pass |
| LWIE · adaptive MTP | LWIE chooses the number of drafts, from the prediction head and from repeated text. It is the default when an application loads LWIE with a prediction head, and the way the several-request driver runs |

## Generation speed

The last point is a prompt of 125K. The coding prompts ask for a repetitive list, so nearly every draft is accepted, and adaptive MTP also takes drafts from the repeated text. [Other kinds of text](#generation-speed-by-kind-of-text) show a smaller lead.

![Generation speed](data/results/figures/generation.png)

[CSV](data/results/figures/generation.csv) · [SVG](data/results/figures/generation.svg)

## Prefill speed

![Prefill speed](data/results/figures/prefill.png)

[CSV](data/results/figures/prefill.csv) · [SVG](data/results/figures/prefill.svg)

## Full-request speedup

The time of the whole request beside llama.cpp without MTP, which is 1. Twice the speed is 2.

![Full-request speedup](data/results/figures/speedup.png)

[CSV](data/results/figures/speedup.csv) · [SVG](data/results/figures/speedup.svg)

## End-to-end throughput

![End-to-end throughput](data/results/figures/throughput.png)

[CSV](data/results/figures/throughput.csv) · [SVG](data/results/figures/throughput.svg)

## Several requests, total generation

Several requests at once run in the [benchmark driver](method.md#several-requests-at-once). The LWIE service answers one request at a time.

![Several requests, total generation](data/results/figures/several-generation.png)

[CSV](data/results/figures/several-generation.csv) · [SVG](data/results/figures/several-generation.svg)

## Several requests, end-to-end throughput

![Several requests, end-to-end throughput](data/results/figures/several-throughput.png)

[CSV](data/results/figures/several-throughput.csv) · [SVG](data/results/figures/several-throughput.svg)

## Memory while the prompt is read, peak

The wired memory of the Mac above its level before the process.

![Memory while the prompt is read, peak](data/results/figures/memory-prompt.png)

[CSV](data/results/figures/memory-prompt.csv) · [SVG](data/results/figures/memory-prompt.svg)

## Memory while the reply is written, peak

![Memory while the reply is written, peak](data/results/figures/memory-reply.png)

[CSV](data/results/figures/memory-reply.csv) · [SVG](data/results/figures/memory-reply.svg)

## Several requests, peak memory of the prompt

![Several requests, peak memory of the prompt](data/results/figures/several-memory-prompt.png)

[CSV](data/results/figures/several-memory-prompt.csv) · [SVG](data/results/figures/several-memory-prompt.svg)

## Several requests, peak memory of the reply

![Several requests, peak memory of the reply](data/results/figures/several-memory.png)

[CSV](data/results/figures/several-memory.csv) · [SVG](data/results/figures/several-memory.svg)

## Two 50K requests at once, total generation

![Two 50K requests at once, total generation](data/results/figures/pair-generation.png)

[CSV](data/results/figures/pair-generation.csv) · [SVG](data/results/figures/pair-generation.svg)

## Two 50K requests at once, prefill

![Two 50K requests at once, prefill](data/results/figures/pair-prefill.png)

[CSV](data/results/figures/pair-prefill.csv) · [SVG](data/results/figures/pair-prefill.svg)

## Generation speed by kind of text

![Generation speed by kind of text](data/results/figures/texts-generation.png)

[CSV](data/results/figures/texts-generation.csv) · [SVG](data/results/figures/texts-generation.svg)

## Several requests of prose, total generation

![Several requests of prose, total generation](data/results/figures/prose-generation.png)

[CSV](data/results/figures/prose-generation.csv) · [SVG](data/results/figures/prose-generation.svg)

## Several requests of prose, end-to-end throughput

![Several requests of prose, end-to-end throughput](data/results/figures/prose-throughput.png)

[CSV](data/results/figures/prose-throughput.csv) · [SVG](data/results/figures/prose-throughput.svg)

## One setting alone

The two charts of the front page, with the values of the charts above.

![Generation speed with MTP](data/results/figures/generation-mtp-on.png)

[CSV](data/results/figures/generation-mtp-on.csv) · [SVG](data/results/figures/generation-mtp-on.svg)

![Full-request speedup with MTP](data/results/figures/speedup-mtp-on.png)

[CSV](data/results/figures/speedup-mtp-on.csv) · [SVG](data/results/figures/speedup-mtp-on.svg)

## Speed in numbers

The first request of each process. `level` marks points where the ranges of the two engines meet.

**MTP off**

| Input | llama.cpp · Request time (s) | LWIE · Request time (s) | Change | llama.cpp · Prefill (tokens/s) | LWIE · Prefill (tokens/s) | Change | llama.cpp · Generation (tokens/s) | LWIE · Generation (tokens/s) | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 42.91 | 38.28 | -10.8% | 1,054.35 | 1,634.35 | +55.0% | 30.61 | 31.81 | +3.9% |
| 20K | 55.40 | 46.01 | -16.9% | 979.16 | 1,588.90 | +62.3% | 29.26 | 30.61 | +4.6% |
| 30K | 69.45 | 54.40 | -21.7% | 911.72 | 1,525.05 | +67.3% | 28.01 | 29.46 | +5.2% |
| 40K | 85.27 | 63.52 | -25.5% | 850.05 | 1,457.79 | +71.5% | 26.78 | 28.35 | +5.8% |
| 50K | 102.75 | 73.19 | -28.8% | 794.97 | 1,397.65 | +75.8% | 25.67 | 27.34 | +6.5% |
| 60K | 122.12 | 83.70 | -31.5% | 746.08 | 1,335.04 | +78.9% | 24.55 | 26.39 | +7.5% |
| 70K | 143.02 | 94.57 | -33.9% | 702.44 | 1,285.50 | +83.0% | 23.58 | 25.50 | +8.1% |
| 80K | 165.78 | 106.09 | -36.0% | 664.01 | 1,237.33 | +86.3% | 22.58 | 24.69 | +9.3% |
| 90K | 190.40 | 118.46 | -37.8% | 628.12 | 1,189.76 | +89.4% | 21.73 | 23.90 | +10.0% |
| 100K | 216.44 | 131.62 | -39.2% | 597.50 | 1,144.92 | +91.6% | 20.86 | 23.10 | +10.8% |
| 110K | 244.32 | 145.31 | -40.5% | 568.95 | 1,102.42 | +93.8% | 20.03 | 22.47 | +12.2% |
| 50K, several-request driver | 102.88 | 73.16 | -28.9% | 793.54 | 1,398.38 | +76.2% | 25.66 | 27.35 | +6.6% |
| 50K × 2 | 176.54 | 123.59 | -30.0% | 793.99 | 1,260.67 | +58.8% | 40.44 | 46.22 | +14.3% |
| 10K, several-request driver | 42.91 | 38.20 | -11.0% | 1,054.42 | 1,642.35 | +55.8% | 30.61 | 31.86 | +4.1% |
| 10K × 2 | 57.32 | 46.91 | -18.2% | 1,061.64 | 1,500.28 | +41.3% | 53.16 | 60.94 | +14.6% |
| 10K × 4 | 81.01 | 66.58 | -17.8% | 1,062.48 | 1,501.31 | +41.3% | 94.32 | 102.47 | +8.6% |
| 10K × 8 | 128.06 | 102.61 | -19.9% | 1,065.17 | 1,496.09 | +40.5% | 154.61 | 166.56 | +7.7% |
| 125K | 289.53 | 168.83 | -41.7% | 531.02 | 1,030.85 | +94.1% | 18.89 | 21.50 | +13.8% |

**One request with MTP: LWIE with adaptive MTP, as an application loads it, beside llama.cpp with four drafts**

| Input | llama.cpp · Request time (s) | LWIE · Request time (s) | Change | llama.cpp · Prefill (tokens/s) | LWIE · Prefill (tokens/s) | Change | llama.cpp · Generation (tokens/s) | LWIE · Generation (tokens/s) | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 23.34 | 13.92 | -40.4% | 965.13 | 1,629.01 | +68.8% | 78.82 | 131.41 | +66.7% |
| 20K | 36.39 | 20.70 | -43.1% | 894.98 | 1,579.76 | +76.5% | 72.85 | 127.17 | +74.6% |
| 30K | 51.20 | 28.02 | -45.3% | 830.99 | 1,521.67 | +83.1% | 67.78 | 123.19 | +81.8% |
| 40K | 67.86 | 36.01 | -46.9% | 774.79 | 1,453.94 | +87.7% | 63.10 | 120.44 | +90.9% |
| 50K | 86.40 | 44.53 | -48.5% | 723.62 | 1,395.72 | +92.9% | 59.12 | 117.48 | +98.7% |
| 60K | 106.94 | 53.93 | -49.6% | 678.07 | 1,333.68 | +96.7% | 55.38 | 114.41 | +106.6% |
| 70K | 129.27 | 63.61 | -50.8% | 638.19 | 1,284.39 | +101.3% | 52.25 | 112.28 | +114.9% |
| 80K | 153.62 | 74.15 | -51.7% | 602.25 | 1,236.56 | +105.3% | 49.24 | 108.24 | +119.8% |
| 90K | 179.65 | 85.24 | -52.5% | 570.64 | 1,189.78 | +108.5% | 46.66 | 106.57 | +128.4% |
| 100K | 208.05 | 97.35 | -53.2% | 540.66 | 1,143.03 | +111.4% | 44.31 | 103.74 | +134.1% |
| 110K | 237.96 | 109.76 | -53.9% | 514.92 | 1,101.43 | +113.9% | 42.08 | 103.43 | +145.8% |
| 10K prose | 35.70 | 26.24 | -26.5% | 964.69 | 1,624.06 | +68.4% | 40.40 | 50.95 | +26.1% |
| 10K conversation | 37.71 | 26.19 | -30.5% | 964.79 | 1,621.24 | +68.0% | 37.41 | 51.09 | +36.6% |
| 125K | 286.66 | 131.52 | -54.1% | 479.79 | 1,031.03 | +114.9% | 39.16 | 99.47 | +154.0% |

**Several-request driver with MTP: LWIE with adaptive MTP beside llama.cpp with four drafts**

| Input | llama.cpp · Request time (s) | LWIE · Request time (s) | Change | llama.cpp · Prefill (tokens/s) | LWIE · Prefill (tokens/s) | Change | llama.cpp · Generation (tokens/s) | LWIE · Generation (tokens/s) | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50K, several-request driver | 86.60 | 44.34 | -48.8% | 723.09 | 1,398.08 | +93.3% | 58.67 | 119.21 | +103.2% |
| 50K × 2 | 165.25 | 89.05 | -46.1% | 722.70 | 1,261.71 | +74.6% | 76.14 | 208.93 | +174.4% |
| 10K, several-request driver | 23.41 | 13.79 | -41.1% | 963.69 | 1,644.42 | +70.6% | 78.35 | 132.74 | +69.4% |
| 10K × 2 | 38.76 | 21.35 | -44.9% | 969.28 | 1,502.21 | +55.0% | 112.82 | 254.64 | +125.7% |
| 10K × 4 | 74.50 | 36.45 | -51.1% | 972.19 | 1,502.43 | +54.5% | 122.60 | 416.49 | +239.7% |
| 10K × 8 | 123.07 | 73.14 | -40.6% | 976.22 | 1,500.56 | +53.7% | 199.15 | 412.70 | +107.2% |
| 10K × 2 prose | 56.49 | 39.70 | -29.7% | 970.83 | 1,505.34 | +55.1% | 57.01 | 77.47 | +35.9% |
| 10K × 4 prose | 108.34 | 58.54 | -46.0% | 971.41 | 1,504.09 | +54.8% | 60.92 | 128.08 | +110.2% |
| 10K × 8 prose | 169.32 | 98.67 | -41.7% | 975.89 | 1,502.17 | +53.9% | 93.70 | 180.21 | +92.3% |

## Memory in numbers

**MTP off**

| Input | llama.cpp · Memory in the prompt, peak (GiB) | LWIE · Memory in the prompt, peak (GiB) | Change | llama.cpp · Memory in the reply, held (GiB) | LWIE · Memory in the reply, held (GiB) | Change | llama.cpp · Memory in the reply, peak (GiB) | LWIE · Memory in the reply, peak (GiB) | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 12.64 | 12.42 | -1.7% | 12.64 | 12.40 | -1.8% | 12.72 | 12.52 | -1.6% |
| 20K | 12.72 | 12.43 | -2.3% | 12.62 | 12.40 | -1.7% | 12.66 | 12.54 | -1.0% |
| 30K | 12.72 | 12.53 | -1.5% | 12.62 | 12.41 | -1.7% | 12.68 | 12.45 | -1.8% |
| 40K | 12.72 | 12.47 | -2.0% | 12.62 | 12.40 | -1.8% | 12.73 | 12.45 | -2.2% |
| 50K | 12.72 | 12.49 | -1.9% | 12.62 | 12.41 | -1.7% | 12.73 | 12.47 | -2.0% |
| 60K | 12.72 | 12.54 | -1.5% | 12.62 | 12.41 | -1.7% | 12.72 | 12.47 | -2.0% |
| 70K | 12.73 | 12.53 | -1.5% | 12.62 | 12.41 | -1.7% | 12.72 | 12.52 | -1.6% |
| 80K | 12.73 | 12.54 | -1.5% | 12.62 | 12.41 | -1.7% | 12.73 | 12.51 | -1.7% |
| 90K | 12.76 | 12.53 | -1.8% | 12.62 | 12.39 | -1.8% | 12.73 | 12.50 | -1.8% |
| 100K | 12.73 | 12.55 | -1.4% | 12.62 | 12.42 | -1.6% | 12.73 | 12.66 | -0.5% level |
| 110K | 12.74 | 12.57 | -1.3% | 12.62 | 12.42 | -1.6% | 12.73 | 12.54 | -1.5% |
| 50K, several-request driver | 10.22 | 11.09 | +8.5% | 10.11 | 9.79 | -3.1% | 10.21 | 10.13 | -0.8% |
| 50K × 2 | 11.82 | 12.64 | +6.9% | 11.72 | 11.87 | +1.3% | 11.82 | 11.98 | +1.3% |
| 10K, several-request driver | 8.98 | 9.50 | +5.8% | 8.88 | 8.52 | -4.1% | 8.96 | 8.90 | -0.7% level |
| 10K × 2 | 9.44 | 10.17 | +7.7% | 9.30 | 9.40 | +1.1% | 9.41 | 9.73 | +3.5% level |
| 10K × 4 | 10.25 | 11.05 | +7.7% | 10.15 | 10.05 | -1.0% | 10.26 | 10.38 | +1.2% |
| 10K × 8 | 11.95 | 13.00 | +8.7% | 11.86 | 11.90 | +0.4% level | 11.96 | 12.02 | +0.5% level |
| 125K | 12.75 | 12.62 | -1.0% | 12.62 | 12.36 | -2.1% | 12.73 | 12.48 | -2.0% |

**One request with MTP: LWIE with adaptive MTP, as an application loads it, beside llama.cpp with four drafts**

| Input | llama.cpp · Memory in the prompt, peak (GiB) | LWIE · Memory in the prompt, peak (GiB) | Change | llama.cpp · Memory in the reply, held (GiB) | LWIE · Memory in the reply, held (GiB) | Change | llama.cpp · Memory in the reply, peak (GiB) | LWIE · Memory in the reply, peak (GiB) | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 13.74 | 13.36 | -2.8% | 13.74 | 13.30 | -3.2% | 13.75 | 13.31 | -3.2% |
| 20K | 13.84 | 13.27 | -4.1% | 13.74 | 13.25 | -3.6% | 13.84 | 13.25 | -4.3% |
| 30K | 13.84 | 13.36 | -3.4% | 13.74 | 13.29 | -3.3% | 13.74 | 13.35 | -2.9% |
| 40K | 13.84 | 13.42 | -3.0% | 13.74 | 13.30 | -3.2% | 13.83 | 13.32 | -3.7% |
| 50K | 13.85 | 13.44 | -3.0% | 13.74 | 13.30 | -3.2% | 13.84 | 13.31 | -3.8% |
| 60K | 13.85 | 13.34 | -3.7% | 13.74 | 13.26 | -3.5% | 13.76 | 13.28 | -3.6% |
| 70K | 13.84 | 13.43 | -3.0% | 13.74 | 13.29 | -3.3% | 13.84 | 13.30 | -3.9% |
| 80K | 13.84 | 13.44 | -2.9% | 13.74 | 13.30 | -3.2% | 13.84 | 13.36 | -3.5% |
| 90K | 13.84 | 13.55 | -2.1% | 13.74 | 13.24 | -3.7% | 13.83 | 13.31 | -3.8% |
| 100K | 13.85 | 13.42 | -3.1% | 13.74 | 13.29 | -3.3% | 13.74 | 13.35 | -2.9% |
| 110K | 13.89 | 13.47 | -3.0% | 13.74 | 13.30 | -3.2% | 13.85 | 13.34 | -3.7% |
| 10K prose | 13.82 | 13.32 | -3.7% | 13.74 | 13.30 | -3.2% | 13.74 | 13.37 | -2.7% |
| 10K conversation | 13.74 | 13.33 | -3.0% | 13.74 | 13.30 | -3.2% | 13.85 | 13.36 | -3.5% |
| 125K | 13.85 | 13.56 | -2.1% | 13.74 | 13.30 | -3.2% | 13.84 | 13.46 | -2.7% |

**Several-request driver with MTP: LWIE with adaptive MTP beside llama.cpp with four drafts**

| Input | llama.cpp · Memory in the prompt, peak (GiB) | LWIE · Memory in the prompt, peak (GiB) | Change | llama.cpp · Memory in the reply, held (GiB) | LWIE · Memory in the reply, held (GiB) | Change | llama.cpp · Memory in the reply, peak (GiB) | LWIE · Memory in the reply, peak (GiB) | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50K, several-request driver | 11.10 | 11.68 | +5.3% | 11.00 | 10.38 | -5.6% | 11.10 | 11.06 | -0.4% level |
| 50K × 2 | 12.91 | 13.44 | +4.1% | 12.82 | 12.34 | -3.7% | 12.85 | 12.68 | -1.3% |
| 10K, several-request driver | 9.65 | 9.89 | +2.4% | 9.66 | 8.96 | -7.2% | 9.66 | 9.29 | -3.8% |
| 10K × 2 | 10.18 | 10.63 | +4.4% | 10.14 | 9.58 | -5.5% | 10.14 | 9.92 | -2.2% |
| 10K × 4 | 11.19 | 11.87 | +6.1% | 11.11 | 10.83 | -2.5% | 11.17 | 11.05 | -1.1% level |
| 10K × 8 | 13.10 | 14.33 | +9.4% | 13.04 | 13.26 | +1.7% | 13.15 | 13.75 | +4.5% |
| 10K × 2 prose | 10.21 | 10.62 | +4.0% | 10.14 | 9.58 | -5.5% | 10.14 | 10.25 | +1.0% level |
| 10K × 4 prose | 11.30 | 11.87 | +5.1% | 11.11 | 10.83 | -2.5% | 11.21 | 10.88 | -2.9% |
| 10K × 8 prose | 13.10 | 14.35 | +9.5% | 13.04 | 13.25 | +1.7% | 13.15 | 13.80 | +5.0% |

## Points where LWIE does not lead

LWIE leads every comparison of speed. These are all of memory, where the project accepts up to 1 GB more than the other engine for the speed. The largest difference is 1.334 GB, at 10K × 8 prose, LWIE · adaptive MTP.

3 of these points are over that limit, all in the reading of the prompt: 10K × 8 prose, LWIE · adaptive MTP, 1.334 GB; 10K × 8, LWIE · adaptive MTP, 1.321 GB; 10K × 8, LWIE, 1.119 GB.

| Input | Arm | Request | Metric | llama.cpp | LWIE | Result |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 100K | LWIE | First request | Memory in the reply, peak | 12.73 GiB | 12.66 GiB | level |
| 50K, several-request driver | LWIE | First request | Memory in the prompt, peak | 10.22 GiB | 11.09 GiB | behind |
| 50K, several-request driver | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 11.10 GiB | 11.68 GiB | behind |
| 50K, several-request driver | LWIE · adaptive MTP | First request | Memory in the reply, peak | 11.10 GiB | 11.06 GiB | level |
| 50K × 2 | LWIE | First request | Memory in the prompt, peak | 11.82 GiB | 12.64 GiB | behind |
| 50K × 2 | LWIE | First request | Memory in the reply, held | 11.72 GiB | 11.87 GiB | behind |
| 50K × 2 | LWIE | First request | Memory in the reply, peak | 11.82 GiB | 11.98 GiB | behind |
| 50K × 2 | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 12.91 GiB | 13.44 GiB | behind |
| 10K, several-request driver | LWIE | First request | Memory in the prompt, peak | 8.98 GiB | 9.50 GiB | behind |
| 10K, several-request driver | LWIE | First request | Memory in the reply, peak | 8.96 GiB | 8.90 GiB | level |
| 10K, several-request driver | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 9.65 GiB | 9.89 GiB | behind |
| 10K × 2 | LWIE | First request | Memory in the prompt, peak | 9.44 GiB | 10.17 GiB | behind |
| 10K × 2 | LWIE | First request | Memory in the reply, held | 9.30 GiB | 9.40 GiB | behind |
| 10K × 2 | LWIE | First request | Memory in the reply, peak | 9.41 GiB | 9.73 GiB | level |
| 10K × 2 | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 10.18 GiB | 10.63 GiB | behind |
| 10K × 4 | LWIE | First request | Memory in the prompt, peak | 10.25 GiB | 11.05 GiB | behind |
| 10K × 4 | LWIE | First request | Memory in the reply, peak | 10.26 GiB | 10.38 GiB | behind |
| 10K × 4 | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 11.19 GiB | 11.87 GiB | behind |
| 10K × 4 | LWIE · adaptive MTP | First request | Memory in the reply, peak | 11.17 GiB | 11.05 GiB | level |
| 10K × 8 | LWIE | First request | Memory in the prompt, peak | 11.95 GiB | 13.00 GiB | behind |
| 10K × 8 | LWIE | First request | Memory in the reply, held | 11.86 GiB | 11.90 GiB | level |
| 10K × 8 | LWIE | First request | Memory in the reply, peak | 11.96 GiB | 12.02 GiB | level |
| 10K × 8 | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 13.10 GiB | 14.33 GiB | behind |
| 10K × 8 | LWIE · adaptive MTP | First request | Memory in the reply, held | 13.04 GiB | 13.26 GiB | behind |
| 10K × 8 | LWIE · adaptive MTP | First request | Memory in the reply, peak | 13.15 GiB | 13.75 GiB | behind |
| 10K × 2 prose | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 10.21 GiB | 10.62 GiB | behind |
| 10K × 2 prose | LWIE · adaptive MTP | First request | Memory in the reply, peak | 10.14 GiB | 10.25 GiB | level |
| 10K × 4 prose | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 11.30 GiB | 11.87 GiB | behind |
| 10K × 8 prose | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 13.10 GiB | 14.35 GiB | behind |
| 10K × 8 prose | LWIE · adaptive MTP | First request | Memory in the reply, held | 13.04 GiB | 13.25 GiB | behind |
| 10K × 8 prose | LWIE · adaptive MTP | First request | Memory in the reply, peak | 13.15 GiB | 13.80 GiB | behind |

## Second request

Measured at 10K and 110K only. LWIE with adaptive MTP answers one request in each process of this study.

| Input | Arm | First (s) | Second (s) | First (tokens/s) | Second (tokens/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| 10K | llama.cpp | 42.91 | 42.90 | 30.61 | 30.61 |
| 10K | LWIE | 38.28 | 38.16 | 31.81 | 31.85 |
| 10K | llama.cpp · MTP, 4 drafts | 23.34 | 23.27 | 78.82 | 79.12 |
| 110K | llama.cpp | 244.32 | 244.40 | 20.03 | 20.02 |
| 110K | LWIE | 145.31 | 145.26 | 22.47 | 22.48 |
| 110K | llama.cpp · MTP, 4 drafts | 237.96 | 237.84 | 42.08 | 42.13 |

## Replies

Every reply to the coding prompts of 10K to 110K equals the stock reference, token by token. These replies part. The [method](method.md#replies) says how each was judged:

| Input | Arm | Compared with | Round | Request | First different token |
| --- | --- | --- | ---: | ---: | ---: |
| 10K conversation | LWIE · adaptive MTP | first study | 1 | 1 | 579 |
| 10K conversation | LWIE · adaptive MTP | first study | 2 | 1 | 579 |
| 10K × 4 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 1 | 1 | 779 |
| 10K × 4 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 2 | 1 | 779 |
| 10K × 8 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 1 | 4 | 978 |
| 10K × 8 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 1 | 5 | 396 |
| 10K × 8 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 1 | 7 | 980 |
| 10K × 8 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 2 | 4 | 978 |
| 10K × 8 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 2 | 5 | 396 |
| 10K × 8 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 2 | 7 | 980 |

5 replies part, each at the same token in both rounds. 4 pass the rule and 1 does not:

| Input | Arm | Request | First different token | Difference of the two logits | Passes the rule |
| --- | --- | ---: | ---: | ---: | ---: |
| 10K conversation | LWIE · adaptive MTP | 1 | 579 | 0.0015 | yes |
| 10K × 4 prose | LWIE · adaptive MTP | 1 | 779 | 0.0026 | yes |
| 10K × 8 prose | LWIE · adaptive MTP | 4 | 978 | 0.0146 | yes |
| 10K × 8 prose | LWIE · adaptive MTP | 5 | 396 | 0.0019 | yes |
| 10K × 8 prose | LWIE · adaptive MTP | 7 | 980 | 0.0053 | no |

At 10K × 8 prose, request 7, token 980, the two tokens are not llama.cpp's two first choices, as the rule asks. When llama.cpp calculates that position alone, its logits are 19.8929 for token 4184, 19.8884 for token 1024, 19.8876 for token 230242, and 19.7397 for the next one. LWIE wrote token 4184, its first choice. The stored llama.cpp reply has token 230242, its third.

[Every judged place](judged.json) has its tokens and logits.

## Drafts

| Input | Arm | Verifications | Proposed | Accepted | Accepted per verification | Tokens counted |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 20K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 30K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 40K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 50K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 60K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 70K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 80K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 90K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 100K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 110K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 10K prose | llama.cpp · MTP, 4 drafts | 402 | 1,605 | 621 | 1.54 | all |
| 10K conversation | llama.cpp · MTP, 4 drafts | 434 | 1,736 | 589 | 1.36 | all |
| 125K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |

LWIE as an application loads it does not count its drafts, so the table has llama.cpp only. The [fourth study](../omnicoder-m5-pro-v5/report.md) also measured LWIE with four fixed drafts, the setting of llama.cpp. This study leaves that arm out.

## Repeatability

The distance between the lowest and the highest round of a point, on the first request.

| Metric | Points | Median | Largest | Largest at |
| --- | ---: | ---: | ---: | ---: |
| Request time | 82 | 0.1% | 0.9% | LWIE · adaptive MTP, 10K conversation |
| First token | 82 | 0.1% | 0.8% | LWIE · adaptive MTP, 10K conversation |
| Prefill | 82 | 0.1% | 0.8% | LWIE · adaptive MTP, 10K conversation |
| Generation | 82 | 0.2% | 1.1% | LWIE · adaptive MTP, 10K × 2 prose |
| Memory in the prompt, peak | 82 | 0.3% | 3.3% | llama.cpp · MTP, 4 drafts, 10K × 4 prose |
| Memory in the reply, held | 82 | 0.0% | 1.9% | llama.cpp · MTP, 4 drafts, 110K |
| Memory in the reply, peak | 82 | 0.5% | 7.2% | LWIE · adaptive MTP, 10K × 8 |

## The machine

High Power mode, fan at its maximum, rustc 1.100.1 (20ddd0171 2026-11-25), LLVM 23.1.5. Lowest and highest value over the accepted requests.

| Engine | Request | Requests | GPU at the start (°C) | GPU clock (MHz) | Covered by the clock | Hottest GPU (°C) | Slowest fan (rpm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LWIE | First request | 82 | 52 to 65 | 1,619 to 1,620 | 82% to 99% | 82 to 93 | 4,890 to 4,896 |
| LWIE | Second request, without a pause | 4 | 52 to 62 | 1,620 to 1,620 | 98% to 100% | 86 to 93 | 4,891 to 4,893 |
| llama.cpp | First request | 123 | 28 to 65 | 1,619 to 1,620 | 68% to 100% | 67 to 86 | 4,889 to 4,894 |
| llama.cpp | Second request, without a pause | 12 | 32 to 63 | 1,620 to 1,620 | 89% to 100% | 81 to 87 | 4,890 to 4,895 |

Processes in which the Mac wrote memory to its disk: LWIE 8 of 36, LWIE · adaptive MTP 6 of 46, llama.cpp 4 of 54, llama.cpp · MTP, 4 drafts 7 of 69.

## Refused processes

None.

## Evidence

The Mac built `887809e8`, whose tree equals `fb37050a` in main.

- [Summary](data/results/summary.json), [every value](data/results/cells.csv) and [every comparison](data/results/verdicts.json)
- [Records of every process](data/evidence/volumes.json), with the state of the machine and the memory samples, and [checksums](data/SHA256SUMS)
