# LWIE 0.5.0-alpha benchmark report

**OmniCoder-9B Q8_0 on Apple M5 Pro.** This report repeats the [v0.0.1 study](../omnicoder-m5-pro-v2/report.md) on LWIE 0.5.0-alpha and [compares it with v0.0.1](#compared-with-v001). It covers loaded, greedy requests through the public Rust SDK, with 1,024 output tokens per lane. Generated IDs and decoded bytes are checked against the stock llama.cpp reference. First use and native reset are reported separately.

[Method](method.md) · [Reproduction](reproduce.md) · [Evidence](#evidence) · [Issue #57](https://github.com/ddonofrio/lwie/issues/57)

**Read the comparisons with this limit.** v0.0.1 ran again beside the new version at four control points. It processed prompts up to 10.7% faster than in its published study, and its requests took up to 6.5% less time. The cause is unknown. The llama.cpp values and the other v0.0.1 values are the published ones, so part of each gain in prefill and request time may come from this change. Generation speed passed every check. [Control points](#control-points)

## What the measurements show

These results use the first visit of each loaded coding request with MTP enabled at a fixed depth of four, except where stated.

- **10K × 1.** The request took 23.687 s in llama.cpp and 19.192 s in LWIE 0.5.0-alpha. Generation ran at 77.53 and 85.92 tokens/s.
- **110K × 1.** The request took 243.484 s in llama.cpp and 147.773 s in LWIE 0.5.0-alpha. Generation ran at 41.30 and 54.10 tokens/s.
- **Two concurrent 50K prompts.** Aggregate generation ran at 75.00 tokens/s in llama.cpp and 70.20 tokens/s in LWIE 0.5.0-alpha.
- **Eight concurrent 10K prompts.** Aggregate generation ran at 197.51 tokens/s in llama.cpp and 87.06 tokens/s in LWIE 0.5.0-alpha.
- **10K × 1, ordinary load against v0.0.1 in the same rounds.** Request time changed by -60.9% and generation speed by +282.9%. [Same rounds](#same-rounds)
- **100K × 1, ordinary load against v0.0.1 in the same rounds.** Request time changed by -22.5% and generation speed by +208.1%. [Same rounds](#same-rounds)
- **100K × 1, fixed-depth MTP against v0.0.1.** Generation is slower: 56.58 tokens/s against 72.32 for v0.0.1 in the same rounds. The likely cause is that the current version leaves out the matrix attention reader when a prediction head is loaded, which keeps outputs equal to plain steps. No run isolates it. [Journal](../../../.agents/investigations/stock-02.md)

## Scope

The test host was a Mac mini Mac17,16 · M5 Pro with a 15-core Apple M5 Pro CPU, a 16-core GPU, 24 GiB of unified memory and macOS 27.2.1 (26B131). LWIE used rustc 1.100.1 (20ddd0171 2026-11-25), LLVM 23.1.5. Results apply to these frozen inputs, capacities, builds and dispatch settings.

| Engine | Revision | Source | Date (UTC) | Rounds |
| --- | --- | --- | --- | ---: |
| llama.cpp | `7b923e60` | Published values | 2026-12-21 | 8 at 10K and 20K code, 1 elsewhere |
| LWIE 0.0.1 | `a8eb13d0` | Published values, with control points measured again | 2026-12-21 | 8 at 10K and 20K code, 1 elsewhere |
| LWIE 0.5.0-alpha | `c079d8cc` | Measured | 2026-12-24 | 2 per point |

| Study | Experiment | Visits | Excluded | Divergent |
| --- | --- | ---: | ---: | ---: |
| Single request | `m5-omnicoder-v3` | 112 | 0 | 4 |
| 50K · 1 or 2 requests | `m5-omnicoder-v3-parallel-51200` | 24 | 0 | 0 |
| 10K · 1 to 8 requests | `m5-omnicoder-v3-scaling-12288` | 40 | 0 | 0 |
| Single request · ordinary load | `m5-omnicoder-v3-served` | 44 | 0 | 0 |

New points show the midpoint of two rounds. Whiskers and parentheses span the smallest and largest observation. All values are descriptive.

## Observed timings

| Input × lanes | Visit | Arm | Rounds | Request (s) | First token (s) | First output gap (s) | Generation (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10K × 1 | First use | llama.cpp | 8 | 43.647 (43.595 to 43.877) | 9.597 (9.580 to 9.611) | 0.038 (0.035 to 0.040) | 34.048 (34.015 to 34.273) |
| 10K × 1 | First use | LWIE 0.5.0-alpha | 2 | 39.542 (39.336 to 39.749) | 7.324 (7.124 to 7.524) | 0.072 (0.064 to 0.081) | 32.218 (32.212 to 32.225) |
| 10K × 1 | First use | LWIE 0.0.1 | 8 | 40.192 (40.128 to 40.415) | 7.451 (7.425 to 7.670) | 0.084 (0.063 to 0.112) | 32.732 (32.684 to 32.846) |
| 10K × 1 | First use | LWIE 0.5.0-alpha · default load | 2 | 15.592 (15.526 to 15.659) | 7.168 (7.114 to 7.221) | 0.101 (0.100 to 0.101) | 8.424 (8.411 to 8.438) |
| 10K × 1 | First use | llama.cpp · MTP | 8 | 23.687 (23.659 to 23.706) | 10.489 (10.465 to 10.506) | 0.069 (0.066 to 0.071) | 13.194 (13.173 to 13.218) |
| 10K × 1 | First use | LWIE 0.5.0-alpha · MTP | 2 | 19.192 (18.852 to 19.531) | 7.279 (7.156 to 7.403) | 0.071 (0.066 to 0.076) | 11.911 (11.695 to 12.127) |
| 10K × 1 | First use | LWIE 0.0.1 · MTP | 8 | 19.063 (18.974 to 19.370) | 7.524 (7.505 to 7.742) | 0.072 (0.061 to 0.083) | 11.542 (11.467 to 11.783) |
| 10K × 1 | After native reset | llama.cpp | 8 | 44.833 (44.230 to 44.900) | 10.829 (10.208 to 10.868) | 0.034 (0.034 to 0.035) | 34.012 (34.003 to 34.064) |
| 10K × 1 | After native reset | LWIE 0.5.0-alpha | 2 | 39.871 (39.312 to 40.430) | 7.637 (7.088 to 8.186) | 0.089 (0.065 to 0.113) | 32.234 (32.224 to 32.244) |
| 10K × 1 | After native reset | LWIE 0.0.1 | 8 | 41.353 (40.599 to 41.511) | 8.638 (7.888 to 8.721) | 0.088 (0.082 to 0.110) | 32.711 (32.689 to 32.814) |
| 10K × 1 | After native reset | LWIE 0.5.0-alpha · default load | 2 | 15.710 (15.430 to 15.989) | 7.247 (7.054 to 7.440) | 0.079 (0.078 to 0.079) | 8.463 (8.376 to 8.550) |
| 10K × 1 | After native reset | llama.cpp · MTP | 8 | 24.323 (23.830 to 24.461) | 11.152 (10.672 to 11.290) | 0.063 (0.063 to 0.064) | 13.169 (13.139 to 13.199) |
| 10K × 1 | After native reset | LWIE 0.5.0-alpha · MTP | 2 | 19.653 (18.867 to 20.438) | 7.638 (7.167 to 8.110) | 0.060 (0.059 to 0.061) | 12.013 (11.699 to 12.328) |
| 10K × 1 | After native reset | LWIE 0.0.1 · MTP | 8 | 20.284 (20.063 to 20.709) | 8.227 (8.120 to 8.491) | 0.060 (0.059 to 0.060) | 12.065 (11.941 to 12.223) |
| 100K × 1 | First use | llama.cpp | 1 | 221.373 | 171.387 | 0.053 | 49.986 |
| 100K × 1 | First use | LWIE 0.5.0-alpha | 2 | 142.184 (141.950 to 142.417) | 97.957 (97.743 to 98.171) | 0.074 (0.074 to 0.074) | 44.227 (44.207 to 44.246) |
| 100K × 1 | First use | LWIE 0.0.1 | 1 | 156.230 | 111.222 | 0.120 | 45.007 |
| 100K × 1 | First use | LWIE 0.5.0-alpha · default load | 2 | 113.135 (112.508 to 113.763) | 98.776 (98.151 to 99.401) | 0.154 (0.146 to 0.161) | 14.359 (14.357 to 14.362) |
| 100K × 1 | First use | llama.cpp · MTP | 1 | 212.492 | 188.995 | 0.122 | 23.497 |
| 100K × 1 | First use | LWIE 0.5.0-alpha · MTP | 2 | 128.919 (128.543 to 129.294) | 110.835 (110.445 to 111.226) | 0.108 (0.101 to 0.116) | 18.082 (18.067 to 18.098) |
| 100K × 1 | First use | LWIE 0.0.1 · MTP | 1 | 132.537 | 118.119 | 0.090 | 14.417 |
| 100K × 1 | After native reset | llama.cpp | 1 | 221.712 | 171.747 | 0.049 | 49.964 |
| 100K × 1 | After native reset | LWIE 0.5.0-alpha | 2 | 142.287 (141.793 to 142.782) | 98.040 (97.584 to 98.495) | 0.075 (0.075 to 0.075) | 44.248 (44.209 to 44.286) |
| 100K × 1 | After native reset | LWIE 0.0.1 | 1 | 153.241 | 108.263 | 0.127 | 44.978 |
| 100K × 1 | After native reset | LWIE 0.5.0-alpha · default load | 2 | 111.868 (111.838 to 111.897) | 97.526 (97.519 to 97.532) | 0.155 (0.132 to 0.177) | 14.342 (14.320 to 14.365) |
| 100K × 1 | After native reset | llama.cpp · MTP | 1 | 212.588 | 189.084 | 0.111 | 23.504 |
| 100K × 1 | After native reset | LWIE 0.5.0-alpha · MTP | 2 | 128.837 (128.775 to 128.898) | 110.758 (110.686 to 110.830) | 0.094 (0.093 to 0.095) | 18.078 (18.067 to 18.088) |
| 100K × 1 | After native reset | LWIE 0.0.1 · MTP | 1 | 129.569 | 115.303 | 0.075 | 14.264 |
| 50K × 2 | First use | llama.cpp | 1 | 179.513 | 127.841 | 0.055 | 51.672 |
| 50K × 2 | First use | LWIE 0.5.0-alpha | 2 | 125.709 (125.573 to 125.846) | 81.181 (81.022 to 81.341) | 0.073 (0.072 to 0.073) | 44.528 (44.505 to 44.551) |
| 50K × 2 | First use | LWIE 0.0.1 | 1 | 134.252 | 89.067 | 0.086 | 45.185 |
| 50K × 2 | First use | llama.cpp · MTP | 1 | 167.918 | 140.639 | 0.163 | 27.280 |
| 50K × 2 | First use | LWIE 0.5.0-alpha · MTP | 2 | 110.579 (110.502 to 110.656) | 81.433 (81.397 to 81.470) | 0.124 (0.123 to 0.125) | 29.144 (29.031 to 29.258) |
| 50K × 2 | First use | LWIE 0.0.1 · MTP | 1 | 114.134 | 87.917 | 0.132 | 26.215 |
| 50K × 2 | After native reset | llama.cpp | 1 | 180.142 | 128.508 | 0.051 | 51.634 |
| 50K × 2 | After native reset | LWIE 0.5.0-alpha | 2 | 125.967 (125.903 to 126.030) | 81.337 (81.327 to 81.348) | 0.099 (0.069 to 0.129) | 44.629 (44.577 to 44.682) |
| 50K × 2 | After native reset | LWIE 0.0.1 | 1 | 133.296 | 88.134 | 0.072 | 45.162 |
| 50K × 2 | After native reset | llama.cpp · MTP | 1 | 168.719 | 140.994 | 0.133 | 27.725 |
| 50K × 2 | After native reset | LWIE 0.5.0-alpha · MTP | 2 | 109.816 (109.692 to 109.941) | 80.800 (80.679 to 80.921) | 0.117 (0.117 to 0.118) | 29.015 (29.011 to 29.018) |
| 50K × 2 | After native reset | LWIE 0.0.1 · MTP | 1 | 111.229 | 85.739 | 0.105 | 25.488 |
| 10K × 8 | First use | llama.cpp | 1 | 129.560 | 75.869 | 0.053 | 53.692 |
| 10K × 8 | First use | LWIE 0.5.0-alpha | 2 | 119.942 (119.889 to 119.995) | 56.626 (56.619 to 56.633) | 0.093 (0.093 to 0.094) | 63.316 (63.256 to 63.376) |
| 10K × 8 | First use | LWIE 0.0.1 | 1 | 125.770 | 61.125 | 0.180 | 64.644 |
| 10K × 8 | First use | llama.cpp · MTP | 1 | 123.972 | 82.538 | 0.206 | 41.435 |
| 10K × 8 | First use | LWIE 0.5.0-alpha · MTP | 2 | 150.742 (150.709 to 150.775) | 56.739 (56.671 to 56.807) | 0.342 (0.336 to 0.347) | 94.000 (93.965 to 94.035) |
| 10K × 8 | First use | LWIE 0.0.1 · MTP | 1 | 154.493 | 60.252 | 0.344 | 94.238 |
| 10K × 8 | After native reset | llama.cpp | 1 | 129.817 | 76.232 | 0.053 | 53.585 |
| 10K × 8 | After native reset | LWIE 0.5.0-alpha | 2 | 119.300 (119.265 to 119.336) | 56.802 (56.712 to 56.891) | 0.120 (0.088 to 0.151) | 62.499 (62.445 to 62.553) |
| 10K × 8 | After native reset | LWIE 0.0.1 | 1 | 122.311 | 59.339 | 0.127 | 62.971 |
| 10K × 8 | After native reset | llama.cpp · MTP | 1 | 124.993 | 83.772 | 0.198 | 41.222 |
| 10K × 8 | After native reset | LWIE 0.5.0-alpha · MTP | 2 | 150.687 (150.657 to 150.717) | 56.749 (56.706 to 56.792) | 0.314 (0.312 to 0.315) | 93.935 (93.923 to 93.948) |
| 10K × 8 | After native reset | LWIE 0.0.1 · MTP | 1 | 150.267 | 58.861 | 0.311 | 91.402 |

## Output parity

These outputs differ from the stock reference. Their timings stay out of every panel, and their attempts remain in the ledger. The v0.0.1 study [examined the 10K conversation](../omnicoder-m5-pro-v2/report.md#conversation-parity-diagnostic), which diverged at output token 770.

| Input × lanes | Arm | Visit | Divergent rounds | First difference |
| --- | --- | --- | ---: | ---: |
| 10K × 1 conversation | LWIE 0.5.0-alpha · MTP | First use | 2 of 2 | token 770 |
| 10K × 1 conversation | LWIE 0.5.0-alpha · MTP | After native reset | 2 of 2 | token 770 |

## Single-request generation

**Figure 1.** Generation starts at the first output. Each response contributes 1,023 intervals.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](data/results/figures/first/01-single-request-generation-mtp-off.csv) · [Coverage](data/results/figures/first/01-single-request-generation-mtp-off.missing.json) · [SVG](data/results/figures/first/01-single-request-generation-mtp-off.svg)

![Single-request generation · First use · MTP off](data/results/figures/first/01-single-request-generation-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 22.41 tokens/s and llama.cpp gives 19.67 tokens/s.

**MTP on** · [CSV](data/results/figures/first/01-single-request-generation-mtp-on.csv) · [Coverage](data/results/figures/first/01-single-request-generation-mtp-on.missing.json) · [SVG](data/results/figures/first/01-single-request-generation-mtp-on.svg)

![Single-request generation · First use · MTP on](data/results/figures/first/01-single-request-generation-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 54.10 tokens/s and llama.cpp · MTP gives 41.30 tokens/s.

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](data/results/figures/reset/01-single-request-generation-mtp-off.csv) · [Coverage](data/results/figures/reset/01-single-request-generation-mtp-off.missing.json) · [SVG](data/results/figures/reset/01-single-request-generation-mtp-off.svg)

![Single-request generation · After native reset · MTP off](data/results/figures/reset/01-single-request-generation-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 22.42 tokens/s and llama.cpp gives 19.67 tokens/s.

**MTP on** · [CSV](data/results/figures/reset/01-single-request-generation-mtp-on.csv) · [Coverage](data/results/figures/reset/01-single-request-generation-mtp-on.missing.json) · [SVG](data/results/figures/reset/01-single-request-generation-mtp-on.svg)

![Single-request generation · After native reset · MTP on](data/results/figures/reset/01-single-request-generation-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 54.12 tokens/s and llama.cpp · MTP gives 41.33 tokens/s.

</details>

## Single vs. parallel

**Figure 2.** One and two 50K requests share the same 51,200-position capacity per lane. The panels show generation and completed requests per hour.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](data/results/figures/first/02-single-vs-parallel-mtp-off.csv) · [Coverage](data/results/figures/first/02-single-vs-parallel-mtp-off.missing.json) · [SVG](data/results/figures/first/02-single-vs-parallel-mtp-off.svg)

![Single vs. parallel · First use · MTP off](data/results/figures/first/02-single-vs-parallel-mtp-off.png)

At 50,000 input tokens and two requests, LWIE 0.5.0-alpha gives 45.95 tokens/s and llama.cpp gives 39.60 tokens/s.

**MTP on** · [CSV](data/results/figures/first/02-single-vs-parallel-mtp-on.csv) · [Coverage](data/results/figures/first/02-single-vs-parallel-mtp-on.missing.json) · [SVG](data/results/figures/first/02-single-vs-parallel-mtp-on.svg)

![Single vs. parallel · First use · MTP on](data/results/figures/first/02-single-vs-parallel-mtp-on.png)

At 50,000 input tokens and two requests, LWIE 0.5.0-alpha · MTP gives 70.20 tokens/s and llama.cpp · MTP gives 75.00 tokens/s.

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](data/results/figures/reset/02-single-vs-parallel-mtp-off.csv) · [Coverage](data/results/figures/reset/02-single-vs-parallel-mtp-off.missing.json) · [SVG](data/results/figures/reset/02-single-vs-parallel-mtp-off.svg)

![Single vs. parallel · After native reset · MTP off](data/results/figures/reset/02-single-vs-parallel-mtp-off.png)

At 50,000 input tokens and two requests, LWIE 0.5.0-alpha gives 45.84 tokens/s and llama.cpp gives 39.62 tokens/s.

**MTP on** · [CSV](data/results/figures/reset/02-single-vs-parallel-mtp-on.csv) · [Coverage](data/results/figures/reset/02-single-vs-parallel-mtp-on.missing.json) · [SVG](data/results/figures/reset/02-single-vs-parallel-mtp-on.svg)

![Single vs. parallel · After native reset · MTP on](data/results/figures/reset/02-single-vs-parallel-mtp-on.png)

At 50,000 input tokens and two requests, LWIE 0.5.0-alpha · MTP gives 70.52 tokens/s and llama.cpp · MTP gives 73.80 tokens/s.

</details>

## Full-request speedup

**Figure 3.** The published stock llama.cpp request time with MTP off, at the same input length, capacity and visit, divided by each request time. The MTP-on panels use that same reference.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](data/results/figures/first/03-full-request-speedup-mtp-off.csv) · [Coverage](data/results/figures/first/03-full-request-speedup-mtp-off.missing.json) · [SVG](data/results/figures/first/03-full-request-speedup-mtp-off.svg)

![Full-request speedup · First use · MTP off](data/results/figures/first/03-full-request-speedup-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 1.54× and llama.cpp gives 1.00×.

**MTP on** · [CSV](data/results/figures/first/03-full-request-speedup-mtp-on.csv) · [Coverage](data/results/figures/first/03-full-request-speedup-mtp-on.missing.json) · [SVG](data/results/figures/first/03-full-request-speedup-mtp-on.svg)

![Full-request speedup · First use · MTP on](data/results/figures/first/03-full-request-speedup-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 1.69× and llama.cpp · MTP gives 1.03×.

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](data/results/figures/reset/03-full-request-speedup-mtp-off.csv) · [Coverage](data/results/figures/reset/03-full-request-speedup-mtp-off.missing.json) · [SVG](data/results/figures/reset/03-full-request-speedup-mtp-off.svg)

![Full-request speedup · After native reset · MTP off](data/results/figures/reset/03-full-request-speedup-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 1.55× and llama.cpp gives 1.00×.

**MTP on** · [CSV](data/results/figures/reset/03-full-request-speedup-mtp-on.csv) · [Coverage](data/results/figures/reset/03-full-request-speedup-mtp-on.missing.json) · [SVG](data/results/figures/reset/03-full-request-speedup-mtp-on.svg)

![Full-request speedup · After native reset · MTP on](data/results/figures/reset/03-full-request-speedup-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 1.70× and llama.cpp · MTP gives 1.03×.

</details>

## Single-request prefill

**Figure 4.** The clock covers formatted input processing through synchronized logits in stock and through fused greedy selection in LWIE.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](data/results/figures/first/04-single-request-prefill-mtp-off.csv) · [Coverage](data/results/figures/first/04-single-request-prefill-mtp-off.missing.json) · [SVG](data/results/figures/first/04-single-request-prefill-mtp-off.svg)

![Single-request prefill · First use · MTP off](data/results/figures/first/04-single-request-prefill-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 945.58 tokens/s and llama.cpp gives 555.23 tokens/s.

**MTP on** · [CSV](data/results/figures/first/04-single-request-prefill-mtp-on.csv) · [Coverage](data/results/figures/first/04-single-request-prefill-mtp-on.missing.json) · [SVG](data/results/figures/first/04-single-request-prefill-mtp-on.svg)

![Single-request prefill · First use · MTP on](data/results/figures/first/04-single-request-prefill-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 853.64 tokens/s and llama.cpp · MTP gives 502.94 tokens/s.

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](data/results/figures/reset/04-single-request-prefill-mtp-off.csv) · [Coverage](data/results/figures/reset/04-single-request-prefill-mtp-off.missing.json) · [SVG](data/results/figures/reset/04-single-request-prefill-mtp-off.svg)

![Single-request prefill · After native reset · MTP off](data/results/figures/reset/04-single-request-prefill-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 948.14 tokens/s and llama.cpp gives 552.87 tokens/s.

**MTP on** · [CSV](data/results/figures/reset/04-single-request-prefill-mtp-on.csv) · [Coverage](data/results/figures/reset/04-single-request-prefill-mtp-on.missing.json) · [SVG](data/results/figures/reset/04-single-request-prefill-mtp-on.svg)

![Single-request prefill · After native reset · MTP on](data/results/figures/reset/04-single-request-prefill-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 854.49 tokens/s and llama.cpp · MTP gives 502.95 tokens/s.

</details>

## Parallel prefill

**Figure 5.** Input throughput uses the shared batch interval. LWIE records each lane's prefill and releases first outputs at a shared barrier.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](data/results/figures/first/05-parallel-prefill-mtp-off.csv) · [Coverage](data/results/figures/first/05-parallel-prefill-mtp-off.missing.json) · [SVG](data/results/figures/first/05-parallel-prefill-mtp-off.svg)

![Parallel prefill · First use · MTP off](data/results/figures/first/05-parallel-prefill-mtp-off.png)

At 50,000 input tokens and two requests, LWIE 0.5.0-alpha gives 1,231.82 tokens/s and llama.cpp gives 782.23 tokens/s.

**MTP on** · [CSV](data/results/figures/first/05-parallel-prefill-mtp-on.csv) · [Coverage](data/results/figures/first/05-parallel-prefill-mtp-on.missing.json) · [SVG](data/results/figures/first/05-parallel-prefill-mtp-on.svg)

![Parallel prefill · First use · MTP on](data/results/figures/first/05-parallel-prefill-mtp-on.png)

At 50,000 input tokens and two requests, LWIE 0.5.0-alpha · MTP gives 1,228.00 tokens/s and llama.cpp · MTP gives 711.07 tokens/s.

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](data/results/figures/reset/05-parallel-prefill-mtp-off.csv) · [Coverage](data/results/figures/reset/05-parallel-prefill-mtp-off.missing.json) · [SVG](data/results/figures/reset/05-parallel-prefill-mtp-off.svg)

![Parallel prefill · After native reset · MTP off](data/results/figures/reset/05-parallel-prefill-mtp-off.png)

At 50,000 input tokens and two requests, LWIE 0.5.0-alpha gives 1,229.47 tokens/s and llama.cpp gives 778.27 tokens/s.

**MTP on** · [CSV](data/results/figures/reset/05-parallel-prefill-mtp-on.csv) · [Coverage](data/results/figures/reset/05-parallel-prefill-mtp-on.missing.json) · [SVG](data/results/figures/reset/05-parallel-prefill-mtp-on.svg)

![Parallel prefill · After native reset · MTP on](data/results/figures/reset/05-parallel-prefill-mtp-on.png)

At 50,000 input tokens and two requests, LWIE 0.5.0-alpha · MTP gives 1,237.64 tokens/s and llama.cpp · MTP gives 709.37 tokens/s.

</details>

## End-to-end throughput

**Figure 6.** Completed requests per hour uses the loaded batch duration from arrival to delivery. The reset visit includes native reset.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](data/results/figures/first/06-end-to-end-throughput-mtp-off.csv) · [Coverage](data/results/figures/first/06-end-to-end-throughput-mtp-off.missing.json) · [SVG](data/results/figures/first/06-end-to-end-throughput-mtp-off.svg)

![End-to-end throughput · First use · MTP off](data/results/figures/first/06-end-to-end-throughput-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 22.22 completed requests/hour and llama.cpp gives 14.39 completed requests/hour.

**MTP on** · [CSV](data/results/figures/first/06-end-to-end-throughput-mtp-on.csv) · [Coverage](data/results/figures/first/06-end-to-end-throughput-mtp-on.missing.json) · [SVG](data/results/figures/first/06-end-to-end-throughput-mtp-on.svg)

![End-to-end throughput · First use · MTP on](data/results/figures/first/06-end-to-end-throughput-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 24.36 completed requests/hour and llama.cpp · MTP gives 14.79 completed requests/hour.

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](data/results/figures/reset/06-end-to-end-throughput-mtp-off.csv) · [Coverage](data/results/figures/reset/06-end-to-end-throughput-mtp-off.missing.json) · [SVG](data/results/figures/reset/06-end-to-end-throughput-mtp-off.svg)

![End-to-end throughput · After native reset · MTP off](data/results/figures/reset/06-end-to-end-throughput-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 22.27 completed requests/hour and llama.cpp gives 14.34 completed requests/hour.

**MTP on** · [CSV](data/results/figures/reset/06-end-to-end-throughput-mtp-on.csv) · [Coverage](data/results/figures/reset/06-end-to-end-throughput-mtp-on.missing.json) · [SVG](data/results/figures/reset/06-end-to-end-throughput-mtp-on.svg)

![End-to-end throughput · After native reset · MTP on](data/results/figures/reset/06-end-to-end-throughput-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 24.38 completed requests/hour and llama.cpp · MTP gives 14.78 completed requests/hour.

</details>

## Scalability

**Figure 7.** One, two, four and eight independent 10K requests share the 12,288-position capacity per lane.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](data/results/figures/first/07-scalability-mtp-off.csv) · [Coverage](data/results/figures/first/07-scalability-mtp-off.missing.json) · [SVG](data/results/figures/first/07-scalability-mtp-off.svg)

![Scalability · First use · MTP off](data/results/figures/first/07-scalability-mtp-off.png)

At 10,000 input tokens and eight requests, LWIE 0.5.0-alpha gives 129.26 tokens/s and llama.cpp gives 152.43 tokens/s.

**MTP on** · [CSV](data/results/figures/first/07-scalability-mtp-on.csv) · [Coverage](data/results/figures/first/07-scalability-mtp-on.missing.json) · [SVG](data/results/figures/first/07-scalability-mtp-on.svg)

![Scalability · First use · MTP on](data/results/figures/first/07-scalability-mtp-on.png)

At 10,000 input tokens and eight requests, LWIE 0.5.0-alpha · MTP gives 87.06 tokens/s and llama.cpp · MTP gives 197.51 tokens/s.

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](data/results/figures/reset/07-scalability-mtp-off.csv) · [Coverage](data/results/figures/reset/07-scalability-mtp-off.missing.json) · [SVG](data/results/figures/reset/07-scalability-mtp-off.svg)

![Scalability · After native reset · MTP off](data/results/figures/reset/07-scalability-mtp-off.png)

At 10,000 input tokens and eight requests, LWIE 0.5.0-alpha gives 130.95 tokens/s and llama.cpp gives 152.73 tokens/s.

**MTP on** · [CSV](data/results/figures/reset/07-scalability-mtp-on.csv) · [Coverage](data/results/figures/reset/07-scalability-mtp-on.missing.json) · [SVG](data/results/figures/reset/07-scalability-mtp-on.svg)

![Scalability · After native reset · MTP on](data/results/figures/reset/07-scalability-mtp-on.png)

At 10,000 input tokens and eight requests, LWIE 0.5.0-alpha · MTP gives 87.12 tokens/s and llama.cpp · MTP gives 198.54 tokens/s.

</details>

## Memory efficiency

**Figure 8.** The denominator is peak process RSS sampled during that visit's generation interval. The published llama.cpp medians come from processes that followed another program, the state with its [lower peak](method.md#reading-the-values). Metal allocation is a separate quantity, compared in the [last section](#compared-with-v001).

<details open>
<summary>First use</summary>

**MTP off** · [CSV](data/results/figures/first/08-memory-efficiency-mtp-off.csv) · [Coverage](data/results/figures/first/08-memory-efficiency-mtp-off.missing.json) · [SVG](data/results/figures/first/08-memory-efficiency-mtp-off.svg)

![Memory efficiency · First use · MTP off](data/results/figures/first/08-memory-efficiency-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 2.79 tokens/s/GiB and llama.cpp gives 1.49 tokens/s/GiB.

**MTP on** · [CSV](data/results/figures/first/08-memory-efficiency-mtp-on.csv) · [Coverage](data/results/figures/first/08-memory-efficiency-mtp-on.missing.json) · [SVG](data/results/figures/first/08-memory-efficiency-mtp-on.svg)

![Memory efficiency · First use · MTP on](data/results/figures/first/08-memory-efficiency-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 6.77 tokens/s/GiB and llama.cpp · MTP gives 2.94 tokens/s/GiB.

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](data/results/figures/reset/08-memory-efficiency-mtp-off.csv) · [Coverage](data/results/figures/reset/08-memory-efficiency-mtp-off.missing.json) · [SVG](data/results/figures/reset/08-memory-efficiency-mtp-off.svg)

![Memory efficiency · After native reset · MTP off](data/results/figures/reset/08-memory-efficiency-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 2.79 tokens/s/GiB and llama.cpp gives 1.49 tokens/s/GiB.

**MTP on** · [CSV](data/results/figures/reset/08-memory-efficiency-mtp-on.csv) · [Coverage](data/results/figures/reset/08-memory-efficiency-mtp-on.missing.json) · [SVG](data/results/figures/reset/08-memory-efficiency-mtp-on.svg)

![Memory efficiency · After native reset · MTP on](data/results/figures/reset/08-memory-efficiency-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 6.77 tokens/s/GiB and llama.cpp · MTP gives 2.94 tokens/s/GiB.

</details>

## MTP acceptance

**Figure 10.** The plotted estimate pools accepted proposals over actual verification calls for the 10K code and prose workloads.

<details open>
<summary>First use</summary>

**MTP acceptance** · [CSV](data/results/figures/first/10-mtp-acceptance.csv) · [Coverage](data/results/figures/first/10-mtp-acceptance.missing.json) · [SVG](data/results/figures/first/10-mtp-acceptance.svg)

![MTP acceptance · First use · MTP acceptance](data/results/figures/first/10-mtp-acceptance.png)

</details>

<details>
<summary>After native reset</summary>

**MTP acceptance** · [CSV](data/results/figures/reset/10-mtp-acceptance.csv) · [Coverage](data/results/figures/reset/10-mtp-acceptance.missing.json) · [SVG](data/results/figures/reset/10-mtp-acceptance.svg)

![MTP acceptance · After native reset · MTP acceptance](data/results/figures/reset/10-mtp-acceptance.png)

</details>

Draft counts of 0.5.0-alpha. The published counts of the other arms are in the [v0.0.1 report](../omnicoder-m5-pro-v2/report.md#mtp-acceptance).

| Input | Visit | Rounds | Verifications | Proposed | Accepted | Rejected | Corrections | Bonuses | Accepted / proposed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K × 1 | First use | 2 | 412 | 1,644 | 1,636 | 8 | 2 | 408 | 99.5% |
| 10K × 1 | After native reset | 2 | 412 | 1,644 | 1,636 | 8 | 2 | 408 | 99.5% |
| 10K × 1 prose | First use | 2 | 920 | 3,674 | 1,128 | 2,546 | 842 | 76 | 30.7% |
| 10K × 1 prose | After native reset | 2 | 920 | 3,674 | 1,128 | 2,546 | 842 | 76 | 30.7% |

## Revision history

**Figure 11.** The 100K request with MTP off in v0.0.1 and in the current version.

<details open>
<summary>First use</summary>

**Revision history** · [CSV](data/results/figures/first/11-revision-history.csv) · [Coverage](data/results/figures/first/11-revision-history.missing.json) · [SVG](data/results/figures/first/11-revision-history.svg)

![Revision history · First use · Revision history](data/results/figures/first/11-revision-history.png)

At 100,000 input tokens and one request, LWIE 0.0.1 gives 899.10 tokens/s and LWIE 0.5.0-alpha gives 1,020.86 tokens/s.

</details>

<details>
<summary>After native reset</summary>

**Revision history** · [CSV](data/results/figures/reset/11-revision-history.csv) · [Coverage](data/results/figures/reset/11-revision-history.missing.json) · [SVG](data/results/figures/reset/11-revision-history.svg)

![Revision history · After native reset · Revision history](data/results/figures/reset/11-revision-history.png)

At 100,000 input tokens and one request, LWIE 0.0.1 gives 923.69 tokens/s and LWIE 0.5.0-alpha gives 1,020.02 tokens/s.

</details>

## Compared with v0.0.1

LWIE 0.5.0-alpha against LWIE 0.0.1. Request time falls when the change is negative. The rates rise when it is positive. v0.0.1 supplies its published values, except in the first table. The [control points](#control-points) check them on today's machine.

### Same rounds

Both versions ran in these rounds at the control points, so the machine conditions are equal. First use. Prefer these changes to the ones against published values, which also contain the change of the machine.

| Input × lanes | Comparison | 0.0.1 request (s) | 0.5.0-alpha request (s) | Request time | Prefill | Generation |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10K × 1 | Ordinary load | 39.89 | 15.59 | -60.9% | +6.3% | +282.9% |
| 10K × 1 | Same settings, MTP off | 39.89 | 39.54 | -0.9% | +4.1% | +0.1% |
| 10K × 1 | Same settings, MTP on | 18.91 | 19.19 | +1.5% | +3.2% | -4.3% |
| 100K × 1 | Ordinary load | 146.03 | 113.14 | -22.5% | +3.0% | +208.1% |
| 100K × 1 | Same settings, MTP off | 146.03 | 142.18 | -2.6% | +3.9% | +0.0% |
| 100K × 1 | Same settings, MTP on | 128.22 | 128.92 | +0.5% | +2.9% | -21.8% |
| 50K × 2 | Same settings, MTP off | 129.07 | 125.71 | -2.6% | +4.1% | +0.1% |
| 50K × 2 | Same settings, MTP on | 112.63 | 110.58 | -1.8% | +6.3% | -10.8% |
| 10K × 8 | Same settings, MTP off | 122.12 | 119.94 | -1.8% | +3.3% | +0.5% |
| 10K × 8 | Same settings, MTP on | 151.96 | 150.74 | -0.8% | +4.3% | -1.3% |

### Ordinary load

What an application gets without choosing options. v0.0.1 loaded the model alone. 0.5.0-alpha finds the prediction head beside it, drafts at a depth it chooses and holds the head in memory. Prefix copies are off here, which changes the [shared prompt blocks](method.md#arms) of a default load.

First use, one request.

| Input | 0.0.1 request (s) | 0.5.0-alpha request (s) | Request time | Prefill | Generation | Metal memory (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 40.19 | 15.59 | -61.2% | +4.0% | +288.5% | 0.89 |
| 20K | 49.37 | 23.92 | -51.5% | +2.8% | +275.7% | 0.89 |
| 30K | 60.70 | 33.44 | -44.9% | +6.7% | +262.7% | 0.89 |
| 40K | 70.85 | 42.80 | -39.6% | +5.8% | +249.6% | 0.89 |
| 50K | 82.38 | 54.29 | -34.1% | +3.4% | +236.0% | 0.89 |
| 60K | 96.91 | 65.82 | -32.1% | +7.6% | +222.2% | 0.89 |
| 70K | 111.67 | 76.99 | -31.1% | +9.8% | +225.8% | 0.89 |
| 80K | 125.63 | 86.94 | -30.8% | +12.8% | +223.7% | 0.89 |
| 90K | 142.22 | 99.50 | -30.0% | +14.7% | +221.5% | 0.89 |
| 100K | 156.23 | 113.14 | -27.6% | +12.6% | +213.4% | 0.89 |
| 110K | 176.32 | 130.95 | -25.7% | +12.0% | +209.8% | 0.89 |

<details open>
<summary>First use</summary>

**Ordinary load** · [CSV](data/results/figures/first/compare-default-generation.csv) · [Coverage](data/results/figures/first/compare-default-generation.missing.json) · [SVG](data/results/figures/first/compare-default-generation.svg)

![Ordinary load · First use · Ordinary load](data/results/figures/first/compare-default-generation.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · default load gives 68.30 tokens/s and LWIE 0.0.1 gives 22.04 tokens/s.

**Ordinary load** · [CSV](data/results/figures/first/compare-default-request.csv) · [Coverage](data/results/figures/first/compare-default-request.missing.json) · [SVG](data/results/figures/first/compare-default-request.svg)

![Ordinary load · First use · Ordinary load](data/results/figures/first/compare-default-request.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · default load gives 27.49 completed requests/hour and LWIE 0.0.1 gives 20.42 completed requests/hour.

</details>

<details>
<summary>After native reset</summary>

**Ordinary load** · [CSV](data/results/figures/reset/compare-default-generation.csv) · [Coverage](data/results/figures/reset/compare-default-generation.missing.json) · [SVG](data/results/figures/reset/compare-default-generation.svg)

![Ordinary load · After native reset · Ordinary load](data/results/figures/reset/compare-default-generation.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · default load gives 68.45 tokens/s and LWIE 0.0.1 gives 22.05 tokens/s.

**Ordinary load** · [CSV](data/results/figures/reset/compare-default-request.csv) · [Coverage](data/results/figures/reset/compare-default-request.missing.json) · [SVG](data/results/figures/reset/compare-default-request.svg)

![Ordinary load · After native reset · Ordinary load](data/results/figures/reset/compare-default-request.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · default load gives 27.62 completed requests/hour and LWIE 0.0.1 gives 20.73 completed requests/hour.

</details>

### Same settings, MTP off

First use, one request.

| Input | 0.0.1 request (s) | 0.5.0-alpha request (s) | Request time | Prefill | Generation | Metal memory (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 40.19 | 39.54 | -1.6% | +1.8% | +1.6% | 0.00 |
| 20K | 49.37 | 47.88 | -3.0% | +6.4% | +1.7% | 0.00 |
| 30K | 60.70 | 57.34 | -5.5% | +12.3% | +1.7% | 0.00 |
| 40K | 70.85 | 67.09 | -5.3% | +10.4% | +1.6% | 0.00 |
| 50K | 82.38 | 77.93 | -5.4% | +9.5% | +1.6% | 0.00 |
| 60K | 96.91 | 89.09 | -8.1% | +14.4% | +1.5% | 0.00 |
| 70K | 111.67 | 101.71 | -8.9% | +14.8% | +2.2% | 0.00 |
| 80K | 125.63 | 114.40 | -8.9% | +14.4% | +1.7% | 0.00 |
| 90K | 142.22 | 128.81 | -9.4% | +14.7% | +1.9% | 0.00 |
| 100K | 156.23 | 142.18 | -9.0% | +13.5% | +1.8% | 0.00 |
| 110K | 176.32 | 161.99 | -8.1% | +11.7% | +1.6% | 0.00 |

Concurrent requests, first use.

| Input × lanes | 0.0.1 (tokens/s) | 0.5.0-alpha (tokens/s) | Generation | Prefill | Request time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50K × 1 | 26.86 | 27.23 | +1.4% | +8.3% | -4.7% |
| 50K × 2 | 45.28 | 45.95 | +1.5% | +9.7% | -6.4% |
| 10K × 1 | 31.28 | 31.77 | +1.6% | +8.7% | -2.8% |
| 10K × 2 | 59.80 | 60.44 | +1.1% | +4.5% | -2.0% |
| 10K × 4 | 99.66 | 100.06 | +0.4% | +5.5% | -2.4% |
| 10K × 8 | 126.60 | 129.26 | +2.1% | +7.9% | -4.6% |

<details open>
<summary>First use</summary>

**MTP off** · [CSV](data/results/figures/first/compare-prefill-mtp-off.csv) · [Coverage](data/results/figures/first/compare-prefill-mtp-off.missing.json) · [SVG](data/results/figures/first/compare-prefill-mtp-off.svg)

![Comparison · First use · MTP off](data/results/figures/first/compare-prefill-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 945.58 tokens/s and LWIE 0.0.1 gives 846.72 tokens/s.

**MTP off** · [CSV](data/results/figures/first/compare-generation-mtp-off.csv) · [Coverage](data/results/figures/first/compare-generation-mtp-off.missing.json) · [SVG](data/results/figures/first/compare-generation-mtp-off.svg)

![Comparison · First use · MTP off](data/results/figures/first/compare-generation-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 22.41 tokens/s and LWIE 0.0.1 gives 22.04 tokens/s.

**MTP off** · [CSV](data/results/figures/first/compare-request-mtp-off.csv) · [Coverage](data/results/figures/first/compare-request-mtp-off.missing.json) · [SVG](data/results/figures/first/compare-request-mtp-off.svg)

![Comparison · First use · MTP off](data/results/figures/first/compare-request-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 22.22 completed requests/hour and LWIE 0.0.1 gives 20.42 completed requests/hour.

**MTP off** · [CSV](data/results/figures/first/compare-memory-mtp-off.csv) · [Coverage](data/results/figures/first/compare-memory-mtp-off.missing.json) · [SVG](data/results/figures/first/compare-memory-mtp-off.svg)

![Comparison · First use · MTP off](data/results/figures/first/compare-memory-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 13.54 GiB and LWIE 0.0.1 gives 13.53 GiB.

**MTP off** · [CSV](data/results/figures/first/compare-concurrency-mtp-off.csv) · [Coverage](data/results/figures/first/compare-concurrency-mtp-off.missing.json) · [SVG](data/results/figures/first/compare-concurrency-mtp-off.svg)

![Comparison · First use · MTP off](data/results/figures/first/compare-concurrency-mtp-off.png)

At 10,000 input tokens and eight requests, LWIE 0.5.0-alpha gives 129.26 tokens/s and LWIE 0.0.1 gives 126.60 tokens/s.

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](data/results/figures/reset/compare-prefill-mtp-off.csv) · [Coverage](data/results/figures/reset/compare-prefill-mtp-off.missing.json) · [SVG](data/results/figures/reset/compare-prefill-mtp-off.svg)

![Comparison · After native reset · MTP off](data/results/figures/reset/compare-prefill-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 948.14 tokens/s and LWIE 0.0.1 gives 864.54 tokens/s.

**MTP off** · [CSV](data/results/figures/reset/compare-generation-mtp-off.csv) · [Coverage](data/results/figures/reset/compare-generation-mtp-off.missing.json) · [SVG](data/results/figures/reset/compare-generation-mtp-off.svg)

![Comparison · After native reset · MTP off](data/results/figures/reset/compare-generation-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 22.42 tokens/s and LWIE 0.0.1 gives 22.05 tokens/s.

**MTP off** · [CSV](data/results/figures/reset/compare-request-mtp-off.csv) · [Coverage](data/results/figures/reset/compare-request-mtp-off.missing.json) · [SVG](data/results/figures/reset/compare-request-mtp-off.svg)

![Comparison · After native reset · MTP off](data/results/figures/reset/compare-request-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 22.27 completed requests/hour and LWIE 0.0.1 gives 20.73 completed requests/hour.

**MTP off** · [CSV](data/results/figures/reset/compare-memory-mtp-off.csv) · [Coverage](data/results/figures/reset/compare-memory-mtp-off.missing.json) · [SVG](data/results/figures/reset/compare-memory-mtp-off.svg)

![Comparison · After native reset · MTP off](data/results/figures/reset/compare-memory-mtp-off.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha gives 13.54 GiB and LWIE 0.0.1 gives 13.53 GiB.

**MTP off** · [CSV](data/results/figures/reset/compare-concurrency-mtp-off.csv) · [Coverage](data/results/figures/reset/compare-concurrency-mtp-off.missing.json) · [SVG](data/results/figures/reset/compare-concurrency-mtp-off.svg)

![Comparison · After native reset · MTP off](data/results/figures/reset/compare-concurrency-mtp-off.png)

At 10,000 input tokens and eight requests, LWIE 0.5.0-alpha gives 130.95 tokens/s and LWIE 0.0.1 gives 129.96 tokens/s.

</details>

### Same settings, MTP on

First use, one request.

| Input | 0.0.1 request (s) | 0.5.0-alpha request (s) | Request time | Prefill | Generation | Metal memory (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 19.06 | 19.19 | +0.7% | +3.4% | -3.1% | 0.00 |
| 20K | 27.37 | 27.45 | +0.3% | +4.3% | -5.7% | 0.00 |
| 30K | 36.20 | 37.52 | +3.7% | +0.5% | -10.0% | 0.00 |
| 40K | 45.97 | 45.88 | -0.2% | +5.2% | -10.8% | 0.00 |
| 50K | 56.90 | 56.14 | -1.3% | +6.0% | -11.8% | 0.00 |
| 60K | 70.08 | 70.92 | +1.2% | +3.3% | -16.5% | 0.00 |
| 70K | 85.35 | 83.42 | -2.3% | +6.1% | -13.2% | 0.00 |
| 80K | 99.99 | 96.17 | -3.8% | +7.9% | -15.0% | 0.00 |
| 90K | 115.92 | 113.07 | -2.5% | +6.3% | -18.4% | 0.00 |
| 100K | 132.54 | 128.92 | -2.7% | +6.6% | -20.3% | 0.00 |
| 110K | 150.75 | 147.77 | -2.0% | +5.6% | -22.7% | 0.00 |

Concurrent requests, first use.

| Input × lanes | 0.0.1 (tokens/s) | 0.5.0-alpha (tokens/s) | Generation | Prefill | Request time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50K × 1 | 79.56 | 68.32 | -14.1% | +3.0% | +1.7% |
| 50K × 2 | 78.05 | 70.20 | -10.0% | +8.0% | -3.1% |
| 10K × 1 | 84.14 | 86.02 | +2.2% | +9.1% | -4.6% |
| 10K × 2 | 87.34 | 81.47 | -6.7% | -2.0% | +5.3% |
| 10K × 4 | 85.53 | 84.02 | -1.8% | +2.6% | +0.2% |
| 10K × 8 | 86.84 | 87.06 | +0.3% | +6.2% | -2.4% |

<details open>
<summary>First use</summary>

**MTP on** · [CSV](data/results/figures/first/compare-prefill-mtp-on.csv) · [Coverage](data/results/figures/first/compare-prefill-mtp-on.missing.json) · [SVG](data/results/figures/first/compare-prefill-mtp-on.svg)

![Comparison · First use · MTP on](data/results/figures/first/compare-prefill-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 853.64 tokens/s and LWIE 0.0.1 · MTP gives 808.07 tokens/s.

**MTP on** · [CSV](data/results/figures/first/compare-generation-mtp-on.csv) · [Coverage](data/results/figures/first/compare-generation-mtp-on.missing.json) · [SVG](data/results/figures/first/compare-generation-mtp-on.svg)

![Comparison · First use · MTP on](data/results/figures/first/compare-generation-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 54.10 tokens/s and LWIE 0.0.1 · MTP gives 69.98 tokens/s.

**MTP on** · [CSV](data/results/figures/first/compare-request-mtp-on.csv) · [Coverage](data/results/figures/first/compare-request-mtp-on.missing.json) · [SVG](data/results/figures/first/compare-request-mtp-on.svg)

![Comparison · First use · MTP on](data/results/figures/first/compare-request-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 24.36 completed requests/hour and LWIE 0.0.1 · MTP gives 23.88 completed requests/hour.

**MTP on** · [CSV](data/results/figures/first/compare-memory-mtp-on.csv) · [Coverage](data/results/figures/first/compare-memory-mtp-on.missing.json) · [SVG](data/results/figures/first/compare-memory-mtp-on.svg)

![Comparison · First use · MTP on](data/results/figures/first/compare-memory-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 14.43 GiB and LWIE 0.0.1 · MTP gives 14.43 GiB.

**MTP on** · [CSV](data/results/figures/first/compare-concurrency-mtp-on.csv) · [Coverage](data/results/figures/first/compare-concurrency-mtp-on.missing.json) · [SVG](data/results/figures/first/compare-concurrency-mtp-on.svg)

![Comparison · First use · MTP on](data/results/figures/first/compare-concurrency-mtp-on.png)

At 10,000 input tokens and eight requests, LWIE 0.5.0-alpha · MTP gives 87.06 tokens/s and LWIE 0.0.1 · MTP gives 86.84 tokens/s.

</details>

<details>
<summary>After native reset</summary>

**MTP on** · [CSV](data/results/figures/reset/compare-prefill-mtp-on.csv) · [Coverage](data/results/figures/reset/compare-prefill-mtp-on.missing.json) · [SVG](data/results/figures/reset/compare-prefill-mtp-on.svg)

![Comparison · After native reset · MTP on](data/results/figures/reset/compare-prefill-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 854.49 tokens/s and LWIE 0.0.1 · MTP gives 824.99 tokens/s.

**MTP on** · [CSV](data/results/figures/reset/compare-generation-mtp-on.csv) · [Coverage](data/results/figures/reset/compare-generation-mtp-on.missing.json) · [SVG](data/results/figures/reset/compare-generation-mtp-on.svg)

![Comparison · After native reset · MTP on](data/results/figures/reset/compare-generation-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 54.12 tokens/s and LWIE 0.0.1 · MTP gives 70.06 tokens/s.

**MTP on** · [CSV](data/results/figures/reset/compare-request-mtp-on.csv) · [Coverage](data/results/figures/reset/compare-request-mtp-on.missing.json) · [SVG](data/results/figures/reset/compare-request-mtp-on.svg)

![Comparison · After native reset · MTP on](data/results/figures/reset/compare-request-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 24.38 completed requests/hour and LWIE 0.0.1 · MTP gives 24.33 completed requests/hour.

**MTP on** · [CSV](data/results/figures/reset/compare-memory-mtp-on.csv) · [Coverage](data/results/figures/reset/compare-memory-mtp-on.missing.json) · [SVG](data/results/figures/reset/compare-memory-mtp-on.svg)

![Comparison · After native reset · MTP on](data/results/figures/reset/compare-memory-mtp-on.png)

At 110,000 input tokens and one request, LWIE 0.5.0-alpha · MTP gives 14.43 GiB and LWIE 0.0.1 · MTP gives 14.43 GiB.

**MTP on** · [CSV](data/results/figures/reset/compare-concurrency-mtp-on.csv) · [Coverage](data/results/figures/reset/compare-concurrency-mtp-on.missing.json) · [SVG](data/results/figures/reset/compare-concurrency-mtp-on.svg)

![Comparison · After native reset · MTP on](data/results/figures/reset/compare-concurrency-mtp-on.png)

At 10,000 input tokens and eight requests, LWIE 0.5.0-alpha · MTP gives 87.12 tokens/s and LWIE 0.0.1 · MTP gives 89.54 tokens/s.

</details>

### Control points

v0.0.1 ran again inside the same rounds. A point passes within 3% of its published value with MTP off and 5% with MTP on. The failed points all show a faster machine. The other points passed.

| Input × lanes | MTP | Visit | Metric | Published | Measured | Change | Result |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 10K × 1 | off | First use | Request time | 40.19 | 39.89 | -0.8% | Pass |
| 10K × 1 | off | First use | Prefill | 1,342.05 | 1,312.74 | -2.2% | Pass |
| 10K × 1 | off | First use | Generation | 31.25 | 31.71 | +1.5% | Pass |
| 10K × 1 | on | First use | Request time | 19.06 | 18.91 | -0.8% | Pass |
| 10K × 1 | on | First use | Prefill | 1,329.00 | 1,331.48 | +0.2% | Pass |
| 10K × 1 | on | First use | Generation | 88.63 | 89.74 | +1.2% | Pass |
| 10K × 1 | off | After native reset | Request time | 41.35 | 40.02 | -3.2% | Fail |
| 10K × 1 | off | After native reset | Prefill | 1,157.71 | 1,281.74 | +10.7% | Fail |
| 10K × 1 | off | After native reset | Generation | 31.27 | 31.77 | +1.6% | Pass |
| 10K × 1 | on | After native reset | Request time | 20.28 | 19.10 | -5.8% | Fail |
| 10K × 1 | on | After native reset | Prefill | 1,215.67 | 1,316.62 | +8.3% | Fail |
| 10K × 1 | on | After native reset | Generation | 84.79 | 89.02 | +5.0% | Pass |
| 100K × 1 | off | First use | Request time | 156.23 | 146.03 | -6.5% | Fail |
| 100K × 1 | off | First use | Prefill | 899.10 | 982.50 | +9.3% | Fail |
| 100K × 1 | off | First use | Generation | 22.73 | 23.12 | +1.7% | Pass |
| 100K × 1 | on | First use | Request time | 132.54 | 128.22 | -3.3% | Pass |
| 100K × 1 | on | First use | Prefill | 846.61 | 876.61 | +3.5% | Pass |
| 100K × 1 | on | First use | Generation | 70.96 | 72.32 | +1.9% | Pass |
| 100K × 1 | off | After native reset | Request time | 153.24 | 145.56 | -5.0% | Fail |
| 100K × 1 | off | After native reset | Prefill | 923.69 | 987.27 | +6.9% | Fail |
| 100K × 1 | off | After native reset | Generation | 22.74 | 23.11 | +1.6% | Pass |
| 100K × 1 | on | After native reset | Request time | 129.57 | 128.64 | -0.7% | Pass |
| 100K × 1 | on | After native reset | Prefill | 867.29 | 873.37 | +0.7% | Pass |
| 100K × 1 | on | After native reset | Generation | 71.72 | 72.37 | +0.9% | Pass |
| 50K × 2 | off | First use | Request time | 134.25 | 129.07 | -3.9% | Fail |
| 50K × 2 | off | First use | Prefill | 1,122.76 | 1,183.37 | +5.4% | Fail |
| 50K × 2 | off | First use | Generation | 45.28 | 45.92 | +1.4% | Pass |
| 50K × 2 | on | First use | Request time | 114.13 | 112.63 | -1.3% | Pass |
| 50K × 2 | on | First use | Prefill | 1,137.44 | 1,155.03 | +1.5% | Pass |
| 50K × 2 | on | First use | Generation | 78.05 | 78.73 | +0.9% | Pass |
| 50K × 2 | off | After native reset | Request time | 133.30 | 128.85 | -3.3% | Fail |
| 50K × 2 | off | After native reset | Prefill | 1,134.64 | 1,186.72 | +4.6% | Fail |
| 50K × 2 | off | After native reset | Generation | 45.30 | 45.90 | +1.3% | Pass |
| 50K × 2 | on | After native reset | Request time | 111.23 | 109.03 | -2.0% | Pass |
| 50K × 2 | on | After native reset | Prefill | 1,166.36 | 1,193.38 | +2.3% | Pass |
| 50K × 2 | on | After native reset | Generation | 80.27 | 81.08 | +1.0% | Pass |
| 10K × 8 | off | First use | Request time | 125.77 | 122.12 | -2.9% | Pass |
| 10K × 8 | off | First use | Prefill | 1,308.79 | 1,367.50 | +4.5% | Fail |
| 10K × 8 | off | First use | Generation | 126.60 | 128.64 | +1.6% | Pass |
| 10K × 8 | on | First use | Request time | 154.49 | 151.96 | -1.6% | Pass |
| 10K × 8 | on | First use | Prefill | 1,327.77 | 1,351.41 | +1.8% | Pass |
| 10K × 8 | on | First use | Generation | 86.84 | 88.23 | +1.6% | Pass |
| 10K × 8 | off | After native reset | Request time | 122.31 | 121.44 | -0.7% | Pass |
| 10K × 8 | off | After native reset | Prefill | 1,348.50 | 1,359.20 | +0.8% | Pass |
| 10K × 8 | off | After native reset | Generation | 129.96 | 130.78 | +0.6% | Pass |
| 10K × 8 | on | After native reset | Request time | 150.27 | 149.79 | -0.3% | Pass |
| 10K × 8 | on | After native reset | Prefill | 1,359.23 | 1,364.98 | +0.4% | Pass |
| 10K × 8 | on | After native reset | Generation | 89.54 | 89.76 | +0.2% | Pass |

## Evidence

| Study | Manifest | Ledger |
| --- | --- | --- |
| Single request | [Manifest](data/evidence/m5-omnicoder-v3/experiment.json) | [Ledger](data/evidence/m5-omnicoder-v3/runs.jsonl.gz) |
| Single request · ordinary load | [Manifest](data/evidence/m5-omnicoder-v3-served/experiment.json) | [Ledger](data/evidence/m5-omnicoder-v3-served/runs.jsonl.gz) |
| 50K · 1 or 2 requests | [Manifest](data/evidence/m5-omnicoder-v3-parallel-51200/experiment.json) | [Ledger](data/evidence/m5-omnicoder-v3-parallel-51200/runs.jsonl.gz) |
| 10K · 1 to 8 requests | [Manifest](data/evidence/m5-omnicoder-v3-scaling-12288/experiment.json) | [Ledger](data/evidence/m5-omnicoder-v3-scaling-12288/runs.jsonl.gz) |

- [Summary](data/results/summary.json) and [every value by arm and visit](data/results/cells.csv)
- [Evidence volumes](data/evidence/volumes.json) and [checksums](data/SHA256SUMS)
- [Published v0.0.1 evidence](../omnicoder-m5-pro-v2/report.md#evidence-and-audit-tables), source of the llama.cpp and v0.0.1 values
- [Method](method.md) and [reproduction commands](reproduce.md)
