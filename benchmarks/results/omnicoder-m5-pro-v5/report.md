# LWIE 0.59.3-beta beside llama.cpp: Qwen3.5

OmniCoder-9B Q8_0 on a Mac mini with Apple M5 Pro and 24 GiB, macOS 27.2.1 (26B131). Both engines ran side by side, two mirrored rounds, 192 processes, 2026-12-30. Every reply has 1,024 tokens. Each value is the midpoint of the two rounds, and its line joins both.

[Method](method.md) · [Reproduction](reproduce.md) · [Evidence](#evidence) · [Issue #283](https://github.com/ddonofrio/lwie/issues/283) · [LWIE 49b680a8](https://github.com/ddonofrio/lwie/commit/49b680a86861cdd20a98cfbd6f7a500315b8183f) · [llama.cpp 7b923e60](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf)

**The names in the charts.** MTP is multi-token prediction: an engine guesses the next tokens, called drafts, and checks them in one pass.

| Name | What runs |
| --- | --- |
| llama.cpp, LWIE | Each engine without MTP |
| llama.cpp · MTP, 4 drafts | llama.cpp with four drafts in each pass |
| LWIE · MTP, 4 drafts | LWIE held to the same four drafts, to compare the engines alone |
| LWIE · adaptive MTP | LWIE chooses the number of drafts, from the prediction head and from repeated text. It is the default when an application loads LWIE with a prediction head, and the way the several-request driver runs |

## Generation speed

The last point is a prompt of 125K, and the coding prompts accept nearly every draft.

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

## Accepted drafts per verification

At most four drafts per verification. Where the two replies part, both count up to there.

![Accepted drafts per verification](data/results/figures/acceptance.png)

[CSV](data/results/figures/acceptance.csv) · [SVG](data/results/figures/acceptance.svg)

## One setting alone

The four charts of the front page, with the values of the charts above.

![Prefill speed without MTP](data/results/figures/prefill-mtp-off.png)

[CSV](data/results/figures/prefill-mtp-off.csv) · [SVG](data/results/figures/prefill-mtp-off.svg)

![Generation speed with MTP](data/results/figures/generation-mtp-on.png)

[CSV](data/results/figures/generation-mtp-on.csv) · [SVG](data/results/figures/generation-mtp-on.svg)

![Full-request speedup without MTP](data/results/figures/speedup-mtp-off.png)

[CSV](data/results/figures/speedup-mtp-off.csv) · [SVG](data/results/figures/speedup-mtp-off.svg)

![Full-request speedup with MTP](data/results/figures/speedup-mtp-on.png)

[CSV](data/results/figures/speedup-mtp-on.csv) · [SVG](data/results/figures/speedup-mtp-on.svg)

## Speed in numbers

The first request of each process. `level` marks points where the ranges of the two engines meet.

**MTP off**

| Input | llama.cpp · Request time (s) | LWIE · Request time (s) | Change | llama.cpp · Prefill (tokens/s) | LWIE · Prefill (tokens/s) | Change | llama.cpp · Generation (tokens/s) | LWIE · Generation (tokens/s) | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 42.90 | 39.25 | -8.5% | 1,055.11 | 1,403.74 | +33.0% | 30.61 | 31.84 | +4.0% |
| 20K | 55.38 | 47.50 | -14.2% | 978.93 | 1,421.47 | +45.2% | 29.27 | 30.60 | +4.5% |
| 30K | 69.44 | 57.05 | -17.8% | 911.28 | 1,344.72 | +47.6% | 28.01 | 29.44 | +5.1% |
| 40K | 85.29 | 66.70 | -21.8% | 850.26 | 1,305.59 | +53.6% | 26.75 | 28.37 | +6.1% |
| 50K | 102.72 | 77.66 | -24.4% | 795.27 | 1,242.97 | +56.3% | 25.67 | 27.33 | +6.5% |
| 60K | 122.07 | 88.95 | -27.1% | 746.38 | 1,195.21 | +60.1% | 24.54 | 26.40 | +7.6% |
| 70K | 143.05 | 101.30 | -29.2% | 702.32 | 1,144.09 | +62.9% | 23.58 | 25.50 | +8.1% |
| 80K | 165.77 | 113.84 | -31.3% | 664.05 | 1,105.75 | +66.5% | 22.59 | 24.66 | +9.2% |
| 90K | 190.37 | 127.94 | -32.8% | 628.03 | 1,057.24 | +68.3% | 21.74 | 23.89 | +9.9% |
| 100K | 216.48 | 142.14 | -34.3% | 597.29 | 1,020.67 | +70.9% | 20.85 | 23.16 | +11.1% |
| 110K | 244.35 | 158.85 | -35.0% | 569.20 | 970.97 | +70.6% | 20.02 | 22.46 | +12.2% |
| 50K, several-request driver | 102.92 | 77.46 | -24.7% | 793.15 | 1,246.68 | +57.2% | 25.65 | 27.38 | +6.7% |
| 50K × 2 | 176.45 | 125.13 | -29.1% | 794.74 | 1,236.84 | +55.6% | 40.41 | 46.21 | +14.3% |
| 10K, several-request driver | 42.91 | 39.05 | -9.0% | 1,054.33 | 1,431.06 | +35.7% | 30.61 | 31.90 | +4.2% |
| 10K × 2 | 57.34 | 47.72 | -16.8% | 1,061.95 | 1,413.87 | +33.1% | 53.13 | 60.94 | +14.7% |
| 10K × 4 | 81.03 | 68.19 | -15.8% | 1,062.78 | 1,416.19 | +33.3% | 94.31 | 102.45 | +8.6% |
| 10K × 8 | 128.09 | 105.89 | -17.3% | 1,065.01 | 1,407.70 | +32.2% | 154.50 | 166.83 | +8.0% |
| 125K | 289.55 | 185.28 | -36.0% | 530.99 | 907.64 | +70.9% | 18.89 | 21.51 | +13.8% |

**MTP on. Four drafts in both engines, and adaptive MTP in LWIE where the several-request driver runs**

| Input | llama.cpp · Request time (s) | LWIE · Request time (s) | Change | llama.cpp · Prefill (tokens/s) | LWIE · Prefill (tokens/s) | Change | llama.cpp · Generation (tokens/s) | LWIE · Generation (tokens/s) | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 23.34 | 15.73 | -32.6% | 965.06 | 1,406.98 | +45.8% | 78.83 | 118.66 | +50.5% |
| 20K | 36.39 | 23.14 | -36.4% | 894.76 | 1,412.03 | +57.8% | 72.91 | 113.99 | +56.3% |
| 30K | 51.19 | 31.67 | -38.1% | 831.92 | 1,342.83 | +61.4% | 67.63 | 109.70 | +62.2% |
| 40K | 67.84 | 40.26 | -40.7% | 774.94 | 1,304.79 | +68.4% | 63.06 | 106.53 | +68.9% |
| 50K | 86.40 | 50.17 | -41.9% | 723.84 | 1,242.46 | +71.6% | 59.07 | 103.12 | +74.6% |
| 60K | 106.96 | 62.26 | -41.8% | 678.24 | 1,154.02 | +70.1% | 55.32 | 99.62 | +80.1% |
| 70K | 129.28 | 75.88 | -41.3% | 638.13 | 1,070.89 | +67.8% | 52.24 | 97.29 | +86.2% |
| 80K | 153.62 | 89.98 | -41.4% | 602.25 | 1,010.93 | +67.9% | 49.23 | 94.33 | +91.6% |
| 90K | 179.82 | 105.43 | -41.4% | 570.08 | 954.19 | +67.4% | 46.62 | 92.13 | +97.6% |
| 100K | 207.92 | 121.89 | -41.4% | 541.04 | 905.33 | +67.3% | 44.31 | 89.46 | +101.9% |
| 110K | 237.90 | 140.31 | -41.0% | 514.98 | 855.75 | +66.2% | 42.09 | 86.95 | +106.6% |
| 10K prose | 35.69 | 28.29 | -20.7% | 963.86 | 1,382.53 | +43.4% | 40.41 | 48.59 | +20.2% |
| 10K conversation | 37.70 | 27.73 | -26.4% | 964.42 | 1,411.91 | +46.4% | 37.44 | 49.55 | +32.4% |
| 50K, several-request driver | 86.56 | 48.80 | -43.6% | 723.39 | 1,243.61 | +71.9% | 58.67 | 119.00 | +102.8% |
| 50K × 2 | 165.36 | 90.81 | -45.1% | 722.13 | 1,235.30 | +71.1% | 76.12 | 207.48 | +172.6% |
| 10K, several-request driver | 23.43 | 14.72 | -37.2% | 965.06 | 1,425.20 | +47.7% | 78.28 | 132.78 | +69.6% |
| 10K × 2 | 38.77 | 22.30 | -42.5% | 969.48 | 1,408.66 | +45.3% | 112.81 | 252.52 | +123.9% |
| 10K × 4 | 74.51 | 38.27 | -48.6% | 972.51 | 1,408.86 | +44.9% | 122.59 | 414.15 | +237.8% |
| 10K × 8 | 123.08 | 76.88 | -37.5% | 975.95 | 1,404.31 | +43.9% | 199.09 | 411.10 | +106.5% |
| 10K × 2 prose | 56.52 | 40.68 | -28.0% | 970.58 | 1,417.98 | +46.1% | 56.98 | 76.99 | +35.1% |
| 10K × 4 prose | 108.36 | 60.44 | -44.2% | 971.43 | 1,419.05 | +46.1% | 60.91 | 126.88 | +108.3% |
| 10K × 8 prose | 169.38 | 101.72 | -39.9% | 975.87 | 1,410.53 | +44.5% | 93.64 | 181.84 | +94.2% |
| 125K | 286.62 | 170.29 | -40.6% | 479.86 | 790.60 | +64.8% | 39.16 | 83.99 | +114.5% |

**LWIE with adaptive MTP, as an application loads it, beside llama.cpp with MTP and four drafts**

| Input | llama.cpp · Request time (s) | LWIE · Request time (s) | Change | llama.cpp · Prefill (tokens/s) | LWIE · Prefill (tokens/s) | Change | llama.cpp · Generation (tokens/s) | LWIE · Generation (tokens/s) | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 23.34 | 14.88 | -36.3% | 965.06 | 1,421.48 | +47.3% | 78.83 | 130.41 | +65.4% |
| 20K | 36.39 | 22.15 | -39.1% | 894.76 | 1,420.57 | +58.8% | 72.91 | 126.80 | +73.9% |
| 30K | 51.19 | 30.62 | -40.2% | 831.92 | 1,347.60 | +62.0% | 67.63 | 122.40 | +81.0% |
| 40K | 67.84 | 39.14 | -42.3% | 774.94 | 1,307.56 | +68.7% | 63.06 | 119.61 | +89.7% |
| 50K | 86.40 | 48.91 | -43.4% | 723.84 | 1,244.34 | +71.9% | 59.07 | 117.27 | +98.5% |
| 60K | 106.96 | 59.12 | -44.7% | 678.24 | 1,197.26 | +76.5% | 55.32 | 113.60 | +105.4% |
| 70K | 129.28 | 70.41 | -45.5% | 638.13 | 1,143.29 | +79.2% | 52.24 | 111.37 | +113.2% |
| 80K | 153.62 | 81.83 | -46.7% | 602.25 | 1,106.45 | +83.7% | 49.23 | 107.41 | +118.2% |
| 90K | 179.82 | 94.69 | -47.3% | 570.08 | 1,058.43 | +85.7% | 46.62 | 105.94 | +127.2% |
| 100K | 207.92 | 107.68 | -48.2% | 541.04 | 1,022.39 | +89.0% | 44.31 | 103.64 | +133.9% |
| 110K | 237.90 | 122.92 | -48.3% | 514.98 | 973.99 | +89.1% | 42.09 | 102.45 | +143.4% |
| 10K prose | 35.69 | 27.26 | -23.6% | 963.86 | 1,420.69 | +47.4% | 40.41 | 50.59 | +25.2% |
| 10K conversation | 37.70 | 27.26 | -27.7% | 964.42 | 1,422.12 | +47.5% | 37.44 | 50.58 | +35.1% |
| 125K | 286.62 | 147.81 | -48.4% | 479.86 | 909.41 | +89.5% | 39.16 | 98.76 | +152.2% |

## Memory in numbers

**MTP off**

| Input | llama.cpp · Memory in the prompt, peak (GiB) | LWIE · Memory in the prompt, peak (GiB) | Change | llama.cpp · Memory in the reply, held (GiB) | LWIE · Memory in the reply, held (GiB) | Change | llama.cpp · Memory in the reply, peak (GiB) | LWIE · Memory in the reply, peak (GiB) | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 12.63 | 12.48 | -1.2% | 12.63 | 12.39 | -1.9% | 12.72 | 12.51 | -1.7% |
| 20K | 12.71 | 12.37 | -2.7% | 12.62 | 12.35 | -2.2% | 12.68 | 12.45 | -1.7% |
| 30K | 12.71 | 12.48 | -1.9% | 12.62 | 12.40 | -1.7% | 12.70 | 12.50 | -1.5% |
| 40K | 12.72 | 12.48 | -1.9% | 12.63 | 12.40 | -1.8% | 12.73 | 12.51 | -1.8% |
| 50K | 12.72 | 12.49 | -1.8% | 12.62 | 12.40 | -1.7% | 12.73 | 12.52 | -1.6% |
| 60K | 12.74 | 12.66 | -0.6% level | 12.62 | 12.40 | -1.7% | 12.74 | 12.48 | -2.1% |
| 70K | 12.74 | 12.53 | -1.6% | 12.62 | 12.40 | -1.7% | 12.71 | 12.51 | -1.6% |
| 80K | 12.72 | 12.55 | -1.4% | 12.62 | 12.40 | -1.7% | 12.72 | 12.50 | -1.7% |
| 90K | 12.74 | 12.59 | -1.2% | 12.62 | 12.40 | -1.8% | 12.74 | 12.51 | -1.8% |
| 100K | 12.74 | 12.59 | -1.2% | 12.63 | 12.40 | -1.9% | 12.74 | 12.49 | -1.9% |
| 110K | 12.69 | 12.71 | +0.2% level | 12.60 | 12.40 | -1.6% | 12.70 | 12.50 | -1.6% |
| 50K, several-request driver | 10.22 | 11.15 | +9.1% | 10.11 | 9.79 | -3.1% | 10.20 | 10.13 | -0.7% |
| 50K × 2 | 11.84 | 12.50 | +5.6% | 11.72 | 11.86 | +1.2% | 11.82 | 11.96 | +1.2% |
| 10K, several-request driver | 8.98 | 9.56 | +6.5% | 8.88 | 8.52 | -4.1% | 8.94 | 8.85 | -1.0% |
| 10K × 2 | 9.44 | 10.04 | +6.3% | 9.31 | 9.40 | +0.9% | 9.41 | 9.49 | +0.9% |
| 10K × 4 | 10.25 | 10.88 | +6.1% | 10.16 | 10.04 | -1.1% | 10.27 | 10.38 | +1.1% |
| 10K × 8 | 11.93 | 12.58 | +5.5% | 11.82 | 11.93 | +1.0% | 12.03 | 12.37 | +2.8% |
| 125K | 12.74 | 12.57 | -1.3% | 12.63 | 12.34 | -2.3% | 12.74 | 12.45 | -2.3% |

**MTP on. Four drafts in both engines, and adaptive MTP in LWIE where the several-request driver runs**

| Input | llama.cpp · Memory in the prompt, peak (GiB) | LWIE · Memory in the prompt, peak (GiB) | Change | llama.cpp · Memory in the reply, held (GiB) | LWIE · Memory in the reply, held (GiB) | Change | llama.cpp · Memory in the reply, peak (GiB) | LWIE · Memory in the reply, peak (GiB) | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 13.74 | 12.47 | -9.3% | 13.74 | 13.30 | -3.2% | 13.78 | 13.30 | -3.5% |
| 20K | 13.79 | 12.46 | -9.7% | 13.74 | 13.30 | -3.2% | 13.79 | 13.35 | -3.2% |
| 30K | 13.81 | 12.48 | -9.7% | 13.74 | 13.29 | -3.3% | 13.79 | 13.35 | -3.2% |
| 40K | 13.84 | 12.55 | -9.3% | 13.74 | 13.29 | -3.3% | 13.84 | 13.35 | -3.5% |
| 50K | 13.90 | 12.53 | -9.9% | 13.69 | 13.29 | -2.9% | 13.87 | 13.30 | -4.1% |
| 60K | 13.87 | 12.55 | -9.5% | 13.73 | 13.30 | -3.2% | 13.80 | 13.30 | -3.6% |
| 70K | 13.86 | 12.54 | -9.5% | 13.74 | 13.29 | -3.3% | 13.79 | 13.30 | -3.6% |
| 80K | 13.84 | 12.53 | -9.4% | 13.74 | 13.29 | -3.2% | 13.79 | 13.35 | -3.2% |
| 90K | 13.82 | 12.59 | -8.9% | 13.72 | 13.30 | -3.1% | 13.82 | 13.35 | -3.4% |
| 100K | 13.85 | 12.59 | -9.1% | 13.74 | 13.30 | -3.2% | 13.79 | 13.30 | -3.6% |
| 110K | 13.91 | 12.59 | -9.5% | 13.82 | 13.29 | -3.8% | 13.94 | 13.42 | -3.7% |
| 10K prose | 13.83 | 12.42 | -10.2% | 13.74 | 13.29 | -3.2% | 13.74 | 13.40 | -2.5% |
| 10K conversation | 13.74 | 12.38 | -9.9% | 13.74 | 13.25 | -3.5% | 13.84 | 13.28 | -4.0% |
| 50K, several-request driver | 11.12 | 11.10 | -0.1% level | 11.00 | 10.38 | -5.6% | 11.11 | 10.72 | -3.5% |
| 50K × 2 | 12.86 | 12.96 | +0.8% | 12.76 | 12.34 | -3.3% | 12.81 | 12.51 | -2.4% |
| 10K, several-request driver | 9.74 | 9.59 | -1.5% | 9.66 | 8.95 | -7.3% | 9.71 | 9.29 | -4.3% |
| 10K × 2 | 10.23 | 10.19 | -0.3% level | 10.14 | 9.57 | -5.6% | 10.19 | 9.90 | -2.8% |
| 10K × 4 | 11.19 | 11.42 | +2.0% | 11.11 | 10.82 | -2.6% | 11.16 | 11.16 | -0.0% level |
| 10K × 8 | 13.10 | 13.55 | +3.4% | 13.03 | 13.25 | +1.7% | 13.15 | 13.29 | +1.1% |
| 10K × 2 prose | 10.18 | 10.16 | -0.3% level | 10.14 | 9.54 | -5.9% | 10.19 | 9.88 | -3.1% |
| 10K × 4 prose | 11.33 | 11.37 | +0.3% level | 11.11 | 10.83 | -2.5% | 11.21 | 11.17 | -0.4% |
| 10K × 8 prose | 13.10 | 13.61 | +3.9% | 13.04 | 13.25 | +1.6% | 13.15 | 13.47 | +2.4% |
| 125K | 13.84 | 12.69 | -8.3% | 13.74 | 13.29 | -3.3% | 13.85 | 13.29 | -4.0% |

**LWIE with adaptive MTP, as an application loads it, beside llama.cpp with MTP and four drafts**

| Input | llama.cpp · Memory in the prompt, peak (GiB) | LWIE · Memory in the prompt, peak (GiB) | Change | llama.cpp · Memory in the reply, held (GiB) | LWIE · Memory in the reply, held (GiB) | Change | llama.cpp · Memory in the reply, peak (GiB) | LWIE · Memory in the reply, peak (GiB) | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 13.74 | 12.46 | -9.3% | 13.74 | 13.30 | -3.2% | 13.78 | 13.30 | -3.5% |
| 20K | 13.79 | 12.42 | -9.9% | 13.74 | 13.30 | -3.2% | 13.79 | 13.30 | -3.6% |
| 30K | 13.81 | 12.51 | -9.4% | 13.74 | 13.30 | -3.2% | 13.79 | 13.30 | -3.6% |
| 40K | 13.84 | 12.47 | -9.9% | 13.74 | 13.30 | -3.3% | 13.84 | 13.31 | -3.8% |
| 50K | 13.90 | 12.53 | -9.9% | 13.69 | 13.30 | -2.9% | 13.87 | 13.34 | -3.8% |
| 60K | 13.87 | 12.53 | -9.6% | 13.73 | 13.29 | -3.2% | 13.80 | 13.30 | -3.6% |
| 70K | 13.86 | 12.48 | -9.9% | 13.74 | 13.24 | -3.6% | 13.79 | 13.25 | -4.0% |
| 80K | 13.84 | 12.54 | -9.4% | 13.74 | 13.30 | -3.2% | 13.79 | 13.30 | -3.6% |
| 90K | 13.82 | 12.59 | -8.9% | 13.72 | 13.29 | -3.1% | 13.82 | 13.35 | -3.4% |
| 100K | 13.85 | 12.60 | -9.0% | 13.74 | 13.29 | -3.3% | 13.79 | 13.30 | -3.6% |
| 110K | 13.91 | 12.60 | -9.4% | 13.82 | 13.29 | -3.8% | 13.94 | 13.35 | -4.3% |
| 10K prose | 13.83 | 12.47 | -9.8% | 13.74 | 13.29 | -3.2% | 13.74 | 13.36 | -2.7% |
| 10K conversation | 13.74 | 12.41 | -9.6% | 13.74 | 13.29 | -3.3% | 13.84 | 13.34 | -3.6% |
| 125K | 13.84 | 12.66 | -8.6% | 13.74 | 13.29 | -3.3% | 13.85 | 13.32 | -3.8% |

## Points where LWIE does not lead

LWIE leads every comparison of speed. These are all of memory, where the project accepts up to 1 GB more than the other engine for the speed. Every point is within that limit with the ordinary tolerance of a measurement. The largest difference is 1.002 GB, at 50K, several-request driver, LWIE.

| Input | Arm | Request | Metric | llama.cpp | LWIE | Result |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 60K | LWIE | First request | Memory in the prompt, peak | 12.74 GiB | 12.66 GiB | level |
| 110K | LWIE | First request | Memory in the prompt, peak | 12.69 GiB | 12.71 GiB | level |
| 50K, several-request driver | LWIE | First request | Memory in the prompt, peak | 10.22 GiB | 11.15 GiB | behind |
| 50K, several-request driver | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 11.12 GiB | 11.10 GiB | level |
| 50K × 2 | LWIE | First request | Memory in the prompt, peak | 11.84 GiB | 12.50 GiB | behind |
| 50K × 2 | LWIE | First request | Memory in the reply, held | 11.72 GiB | 11.86 GiB | behind |
| 50K × 2 | LWIE | First request | Memory in the reply, peak | 11.82 GiB | 11.96 GiB | behind |
| 50K × 2 | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 12.86 GiB | 12.96 GiB | behind |
| 10K, several-request driver | LWIE | First request | Memory in the prompt, peak | 8.98 GiB | 9.56 GiB | behind |
| 10K × 2 | LWIE | First request | Memory in the prompt, peak | 9.44 GiB | 10.04 GiB | behind |
| 10K × 2 | LWIE | First request | Memory in the reply, held | 9.31 GiB | 9.40 GiB | behind |
| 10K × 2 | LWIE | First request | Memory in the reply, peak | 9.41 GiB | 9.49 GiB | behind |
| 10K × 2 | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 10.23 GiB | 10.19 GiB | level |
| 10K × 4 | LWIE | First request | Memory in the prompt, peak | 10.25 GiB | 10.88 GiB | behind |
| 10K × 4 | LWIE | First request | Memory in the reply, peak | 10.27 GiB | 10.38 GiB | behind |
| 10K × 4 | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 11.19 GiB | 11.42 GiB | behind |
| 10K × 4 | LWIE · adaptive MTP | First request | Memory in the reply, peak | 11.16 GiB | 11.16 GiB | level |
| 10K × 8 | LWIE | First request | Memory in the prompt, peak | 11.93 GiB | 12.58 GiB | behind |
| 10K × 8 | LWIE | First request | Memory in the reply, held | 11.82 GiB | 11.93 GiB | behind |
| 10K × 8 | LWIE | First request | Memory in the reply, peak | 12.03 GiB | 12.37 GiB | behind |
| 10K × 8 | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 13.10 GiB | 13.55 GiB | behind |
| 10K × 8 | LWIE · adaptive MTP | First request | Memory in the reply, held | 13.03 GiB | 13.25 GiB | behind |
| 10K × 8 | LWIE · adaptive MTP | First request | Memory in the reply, peak | 13.15 GiB | 13.29 GiB | behind |
| 10K × 2 prose | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 10.18 GiB | 10.16 GiB | level |
| 10K × 4 prose | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 11.33 GiB | 11.37 GiB | level |
| 10K × 8 prose | LWIE · adaptive MTP | First request | Memory in the prompt, peak | 13.10 GiB | 13.61 GiB | behind |
| 10K × 8 prose | LWIE · adaptive MTP | First request | Memory in the reply, held | 13.04 GiB | 13.25 GiB | behind |
| 10K × 8 prose | LWIE · adaptive MTP | First request | Memory in the reply, peak | 13.15 GiB | 13.47 GiB | behind |

## Second request

Measured at 10K and 110K only.

| Input | Arm | First (s) | Second (s) | First (tokens/s) | Second (tokens/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| 10K | llama.cpp | 42.90 | 42.90 | 30.61 | 30.62 |
| 10K | LWIE | 39.25 | 39.09 | 31.84 | 31.83 |
| 10K | llama.cpp · MTP, 4 drafts | 23.34 | 23.26 | 78.83 | 79.14 |
| 10K | LWIE · MTP, 4 drafts | 15.73 | 15.62 | 118.66 | 118.68 |
| 110K | llama.cpp | 244.35 | 244.52 | 20.02 | 20.03 |
| 110K | LWIE | 158.85 | 158.47 | 22.46 | 22.46 |
| 110K | llama.cpp · MTP, 4 drafts | 237.90 | 237.88 | 42.09 | 42.13 |
| 110K | LWIE · MTP, 4 drafts | 140.31 | 140.15 | 86.95 | 86.95 |

## Replies

Every reply to the coding prompts of 10K to 110K equals the stock reference, token by token. The others part here, by the rounding of each engine or of a joint pass:

| Input | Arm | Compared with | Round | Request | First different token |
| --- | --- | --- | ---: | ---: | ---: |
| 10K conversation | LWIE · MTP, 4 drafts | first study | 1 | 1 | 770 |
| 10K conversation | LWIE · MTP, 4 drafts | first study | 2 | 1 | 770 |
| 10K conversation | LWIE · adaptive MTP | first study | 1 | 1 | 770 |
| 10K conversation | LWIE · adaptive MTP | first study | 2 | 1 | 770 |
| 10K × 4 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 1 | 1 | 779 |
| 10K × 4 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 1 | 2 | 193 |
| 10K × 4 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 2 | 1 | 779 |
| 10K × 4 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 2 | 2 | 193 |
| 10K × 8 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 1 | 4 | 978 |
| 10K × 8 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 1 | 7 | 980 |
| 10K × 8 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 2 | 4 | 978 |
| 10K × 8 prose | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts, round 1 | 2 | 7 | 980 |

## Drafts

| Input | Arm | Verifications | Proposed | Accepted | Accepted per verification | Tokens counted |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 10K | LWIE · MTP, 4 drafts | 206 | 822 | 818 | 3.97 | all |
| 20K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 20K | LWIE · MTP, 4 drafts | 206 | 822 | 818 | 3.97 | all |
| 30K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 30K | LWIE · MTP, 4 drafts | 206 | 822 | 818 | 3.97 | all |
| 40K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 40K | LWIE · MTP, 4 drafts | 206 | 822 | 818 | 3.97 | all |
| 50K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 50K | LWIE · MTP, 4 drafts | 206 | 824 | 817 | 3.97 | all |
| 60K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 60K | LWIE · MTP, 4 drafts | 206 | 824 | 817 | 3.97 | all |
| 70K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 70K | LWIE · MTP, 4 drafts | 206 | 822 | 818 | 3.97 | all |
| 80K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 80K | LWIE · MTP, 4 drafts | 206 | 822 | 818 | 3.97 | all |
| 90K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 90K | LWIE · MTP, 4 drafts | 206 | 822 | 818 | 3.97 | all |
| 100K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 100K | LWIE · MTP, 4 drafts | 206 | 822 | 818 | 3.97 | all |
| 110K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 110K | LWIE · MTP, 4 drafts | 207 | 826 | 817 | 3.95 | all |
| 10K prose | llama.cpp · MTP, 4 drafts | 402 | 1,605 | 621 | 1.54 | all |
| 10K prose | LWIE · MTP, 4 drafts | 460 | 1,837 | 564 | 1.23 | all |
| 10K conversation | llama.cpp · MTP, 4 drafts | 329 | 1,316 | 440 | 1.34 | first 770 |
| 10K conversation | LWIE · MTP, 4 drafts | 351 | 1,404 | 418 | 1.19 | first 770 |
| 125K | llama.cpp · MTP, 4 drafts | 205 | 819 | 819 | 4.00 | all |
| 125K | LWIE · MTP, 4 drafts | 206 | 822 | 818 | 3.97 | all |

## Repeatability

The distance between the two rounds of a point, on the first request.

| Metric | Points | Median | Largest | Largest at |
| --- | ---: | ---: | ---: | ---: |
| Request time | 96 | 0.1% | 1.3% | LWIE · MTP, 4 drafts, 10K prose |
| First token | 96 | 0.1% | 4.6% | LWIE · MTP, 4 drafts, 10K prose |
| Prefill | 96 | 0.1% | 4.6% | LWIE · MTP, 4 drafts, 10K prose |
| Generation | 96 | 0.1% | 1.1% | LWIE · adaptive MTP, 10K × 8 prose |
| Memory in the prompt, peak | 96 | 0.2% | 2.1% | LWIE, 60K |
| Memory in the reply, held | 96 | 0.0% | 1.2% | llama.cpp · MTP, 4 drafts, 110K |
| Memory in the reply, peak | 96 | 0.2% | 2.6% | LWIE · adaptive MTP, 50K × 2 |

## The machine

High Power mode, fan at its maximum, rustc 1.100.1 (20ddd0171 2026-11-25), LLVM 23.1.5. Lowest and highest value over the accepted requests.

| Engine | Request | Requests | GPU at the start (°C) | GPU clock (MHz) | Covered by the clock | Hottest GPU (°C) | Slowest fan (rpm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LWIE | First request | 110 | 54 to 65 | 1,619 to 1,620 | 82% to 99% | 82 to 95 | 4,890 to 4,895 |
| LWIE | Second request, without a pause | 8 | 59 to 65 | 1,620 to 1,620 | 90% to 96% | 86 to 96 | 4,892 to 4,895 |
| llama.cpp | First request | 82 | 48 to 65 | 1,619 to 1,620 | 68% to 100% | 78 to 86 | 4,890 to 4,894 |
| llama.cpp | Second request, without a pause | 8 | 48 to 63 | 1,620 to 1,620 | 89% to 100% | 83 to 87 | 4,890 to 4,895 |

Processes in which the Mac wrote memory to its disk: LWIE 9, LWIE · MTP, 4 drafts 10, LWIE · adaptive MTP 20, llama.cpp · MTP, 4 drafts 5.

## Refused processes

None.

## Evidence

- [Summary](data/results/summary.json), [every value](data/results/cells.csv) and [every comparison](data/results/verdicts.json)
- [Records of every process](data/evidence/volumes.json), with the state of the machine and the memory samples, and [checksums](data/SHA256SUMS)
