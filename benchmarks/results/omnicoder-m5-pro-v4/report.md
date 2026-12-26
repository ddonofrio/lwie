# LWIE 0.41.0-alpha benchmark report

**OmniCoder-9B Q8_0 on Apple M5 Pro.** This report compares LWIE 0.41.0-alpha with stock llama.cpp. Both engines ran side by side in every case, from the same [starting condition](method.md#starting-condition). It covers loaded, greedy requests through the public Rust SDK, with 1,024 output tokens per lane. Generated IDs and decoded bytes are checked against the stock llama.cpp reference.

[Method](method.md) · [Reproduction](reproduce.md) · [Evidence](#evidence) · [Issue #210](https://github.com/ddonofrio/lwie/issues/210)

## What the measurements show

Values of the first request after loading, coding prompts.

- **10K × 1, MTP off.** The request took 43.17 s in llama.cpp and 39.40 s in LWIE 0.41.0-alpha. Generation ran at 30.43 and 31.72 tokens/s.
- **10K × 1, MTP on.** The request took 23.39 s in llama.cpp and 18.88 s in LWIE 0.41.0-alpha. Generation ran at 78.76 and 87.43 tokens/s.
- **10K × 1, ordinary LWIE load.** The request took 15.62 s.
- **110K × 1, MTP off.** The request took 245.72 s in llama.cpp and 161.49 s in LWIE 0.41.0-alpha. Generation ran at 19.96 and 22.40 tokens/s.
- **110K × 1, MTP on.** The request took 239.31 s in llama.cpp and 147.09 s in LWIE 0.41.0-alpha. Generation ran at 41.88 and 54.15 tokens/s.
- **110K × 1, ordinary LWIE load.** The request took 130.79 s.
- **10K × 1 prose, MTP on.** The request took 35.79 s in llama.cpp and 34.69 s in LWIE 0.41.0-alpha. In these two texts the gain of MTP follows the accepted drafts: the coding prompt accepted 100% of the proposed tokens in llama.cpp and 100% in LWIE, and this one 39% and 31%.
- **Two concurrent 50K prompts, MTP off.** All requests together generated 40.09 tokens/s in llama.cpp and 45.57 tokens/s in LWIE 0.41.0-alpha, and finished in 177.06 and 125.88 s.
- **Two concurrent 50K prompts, MTP on.** All requests together generated 75.96 tokens/s in llama.cpp and 70.45 tokens/s in LWIE 0.41.0-alpha, and finished in 165.67 and 110.08 s.
- **Eight concurrent 10K prompts, MTP off.** All requests together generated 154.53 tokens/s in llama.cpp and 131.02 tokens/s in LWIE 0.41.0-alpha, and finished in 128.08 and 119.26 s.
- **Eight concurrent 10K prompts, MTP on.** All requests together generated 199.20 tokens/s in llama.cpp and 87.10 tokens/s in LWIE 0.41.0-alpha, and finished in 123.04 and 151.04 s.

## Scope

The test host was a Mac mini Mac17,16 · M5 Pro with a 15-core Apple M5 Pro CPU, a 16-core GPU, 24 GiB of unified memory and macOS 27.2.1 (26B131). It ran in High Power mode with its fan at the maximum. LWIE used rustc 1.100.1 (20ddd0171 2026-11-25), LLVM 23.1.5. Results apply to these frozen inputs, capacities, builds and settings. The Qwen3.5 engine and the SDK have the same code from this LWIE revision to 0.46.1-alpha, apart from the version number.

| Engine | Revision | Date (UTC) | Rounds |
| --- | --- | --- | ---: |
| llama.cpp | `7b923e60` | 2026-12-26 | 2 |
| LWIE 0.41.0-alpha | `a79cfe8e` | 2026-12-26 | 2 |

| Study | Experiment | Visits | Excluded | Divergent |
| --- | --- | ---: | ---: | ---: |
| Single request | `m5-omnicoder-v4` | 192 | 0 | 4 |
| 50K · 1 or 2 requests | `m5-omnicoder-v4-parallel-51200` | 32 | 0 | 0 |
| 10K · 1 to 8 requests | `m5-omnicoder-v4-scaling-12288` | 64 | 0 | 0 |
| Single request · ordinary load | `m5-omnicoder-v4-served` | 44 | 0 | 0 |

Each value is the midpoint of two rounds. Whiskers and parentheses span both observations. The first request can include work that an engine does once per process, so the second one is reported apart.

## Side by side

**MTP off, first request.** Request time favours LWIE when the change is negative, and the rates when it is positive.

| Study | Input × lanes | llama.cpp (s) | LWIE (s) | Request time | Prefill | Generation |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Single request | 10K × 1 | 43.17 | 39.40 | -8.7% | +33.4% | +4.3% |
| Single request | 20K × 1 | 55.56 | 47.70 | -14.1% | +44.6% | +4.6% |
| Single request | 30K × 1 | 69.67 | 57.33 | -17.7% | +46.7% | +5.3% |
| Single request | 40K × 1 | 85.57 | 67.04 | -21.7% | +53.0% | +6.0% |
| Single request | 50K × 1 | 103.09 | 78.05 | -24.3% | +55.7% | +6.6% |
| Single request | 60K × 1 | 122.63 | 89.22 | -27.2% | +60.5% | +7.5% |
| Single request | 70K × 1 | 143.60 | 101.68 | -29.2% | +62.8% | +8.3% |
| Single request | 80K × 1 | 166.63 | 114.30 | -31.4% | +66.8% | +9.2% |
| Single request | 90K × 1 | 191.08 | 128.59 | -32.7% | +68.0% | +10.0% |
| Single request | 100K × 1 | 217.46 | 142.73 | -34.4% | +71.0% | +11.0% |
| Single request | 110K × 1 | 245.72 | 161.49 | -34.3% | +67.9% | +12.2% |
| 50K · 1 or 2 requests | 50K × 1 | 103.13 | 77.84 | -24.5% | +56.2% | +6.8% |
| 50K · 1 or 2 requests | 50K × 2 | 177.06 | 125.88 | -28.9% | +55.6% | +13.7% |
| 10K · 1 to 8 requests | 10K × 1 | 43.20 | 39.46 | -8.7% | +34.0% | +4.1% |
| 10K · 1 to 8 requests | 10K × 2 | 57.75 | 48.20 | -16.5% | +33.3% | +14.2% |
| 10K · 1 to 8 requests | 10K × 4 | 81.02 | 69.06 | -14.8% | +33.1% | +6.4% |
| 10K · 1 to 8 requests | 10K × 8 | 128.08 | 119.26 | -6.9% | +32.3% | -15.2% |

**MTP on, first request.** Request time favours LWIE when the change is negative, and the rates when it is positive.

| Study | Input × lanes | llama.cpp (s) | LWIE (s) | Request time | Prefill | Generation |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Single request | 10K × 1 | 23.39 | 18.88 | -19.3% | +45.0% | +11.0% |
| Single request | 20K × 1 | 36.49 | 26.65 | -27.0% | +57.3% | +13.5% |
| Single request | 30K × 1 | 51.38 | 35.61 | -30.7% | +60.9% | +15.8% |
| Single request | 40K × 1 | 68.13 | 44.67 | -34.4% | +67.9% | +18.0% |
| Single request | 50K × 1 | 86.74 | 55.14 | -36.4% | +70.8% | +19.7% |
| Single request | 60K × 1 | 107.27 | 67.48 | -37.1% | +69.8% | +21.8% |
| Single request | 70K × 1 | 129.85 | 81.56 | -37.2% | +67.9% | +23.5% |
| Single request | 80K × 1 | 154.38 | 96.10 | -37.8% | +68.0% | +25.4% |
| Single request | 90K × 1 | 180.77 | 111.95 | -38.1% | +67.9% | +26.7% |
| Single request | 100K × 1 | 208.92 | 128.55 | -38.5% | +68.1% | +28.3% |
| Single request | 110K × 1 | 239.31 | 147.09 | -38.5% | +67.6% | +29.3% |
| 50K · 1 or 2 requests | 50K × 1 | 86.83 | 55.10 | -36.5% | +71.0% | +20.1% |
| 50K · 1 or 2 requests | 50K × 2 | 165.67 | 110.08 | -33.6% | +71.2% | -7.3% |
| 10K · 1 to 8 requests | 10K × 1 | 23.49 | 18.81 | -20.0% | +46.6% | +11.9% |
| 10K · 1 to 8 requests | 10K × 2 | 38.75 | 37.57 | -3.1% | +46.0% | -22.6% |
| 10K · 1 to 8 requests | 10K × 4 | 74.56 | 75.32 | +1.0% | +45.3% | -28.9% |
| 10K · 1 to 8 requests | 10K × 8 | 123.04 | 151.04 | +22.8% | +43.6% | -56.3% |

## Repeatability

The distance between the two rounds of each point, on the first request. A difference between the engines that is smaller than this distance is unresolved.

| Metric | Points | Median | Largest | Largest at |
| --- | ---: | ---: | ---: | ---: |
| Request time | 82 | 0.8% | 1.5% | LWIE 0.41.0-alpha · default load, 10K × 1 |
| Prefill | 82 | 0.8% | 1.6% | LWIE 0.41.0-alpha, 100K × 1 |
| Generation | 82 | 0.6% | 2.0% | LWIE 0.41.0-alpha · default load, 10K × 1 |

## The machine

Lowest and highest value over the accepted processes. The GPU temperature at the start is the one before the model loads. The clock is the mean of each request while the GPU is busy, and the share of the request that this reading covers stands beside it. The temperature and the fan cover the whole request.

| Engine | Request | Requests | GPU at the start (°C) | GPU clock (MHz) | Covered by the clock | Hottest GPU (°C) | Slowest fan (rpm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LWIE | First request | 94 | 30 to 65 | 1,619 to 1,620 | 93% to 99% | 83 to 96 | 4,890 to 4,896 |
| LWIE | Second request, without a pause | 94 | 30 to 65 | 1,620 to 1,620 | 91% to 100% | 85 to 98 | 4,890 to 4,895 |
| llama.cpp | First request | 72 | 36 to 65 | 1,619 to 1,620 | 74% to 100% | 77 to 89 | 4,889 to 4,894 |
| llama.cpp | Second request, without a pause | 72 | 36 to 65 | 1,619 to 1,620 | 77% to 100% | 81 to 88 | 4,889 to 4,895 |

## Excluded requests

No process broke a rule.

## Observed timings

| Input × lanes | Visit | Arm | Rounds | Request (s) | First token (s) | First output gap (s) | Generation (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10K × 1 | First request | llama.cpp | 2 | 43.168 (42.901 to 43.436) | 9.544 (9.476 to 9.613) | 0.039 (0.039 to 0.040) | 33.624 (33.425 to 33.823) |
| 10K × 1 | First request | LWIE 0.41.0-alpha | 2 | 39.402 (39.254 to 39.550) | 7.152 (7.117 to 7.188) | 0.071 (0.064 to 0.077) | 32.250 (32.137 to 32.362) |
| 10K × 1 | First request | llama.cpp · MTP | 2 | 23.395 (23.318 to 23.471) | 10.405 (10.382 to 10.428) | 0.090 (0.080 to 0.101) | 12.990 (12.936 to 13.043) |
| 10K × 1 | First request | LWIE 0.41.0-alpha · MTP | 2 | 18.878 (18.821 to 18.936) | 7.176 (7.140 to 7.211) | 0.066 (0.062 to 0.070) | 11.701 (11.679 to 11.723) |
| 10K × 1 | First request | LWIE 0.41.0-alpha · default load | 2 | 15.620 (15.501 to 15.739) | 7.153 (7.116 to 7.189) | 0.110 (0.088 to 0.132) | 8.467 (8.385 to 8.550) |
| 10K × 1 | Second request, without a pause | llama.cpp | 2 | 43.072 (42.896 to 43.249) | 9.521 (9.483 to 9.558) | 0.033 (0.033 to 0.034) | 33.552 (33.413 to 33.690) |
| 10K × 1 | Second request, without a pause | LWIE 0.41.0-alpha | 2 | 39.309 (39.171 to 39.447) | 7.058 (7.041 to 7.075) | 0.083 (0.065 to 0.102) | 32.251 (32.130 to 32.372) |
| 10K × 1 | Second request, without a pause | llama.cpp · MTP | 2 | 23.327 (23.256 to 23.397) | 10.368 (10.345 to 10.391) | 0.062 (0.062 to 0.062) | 12.959 (12.911 to 13.006) |
| 10K × 1 | Second request, without a pause | LWIE 0.41.0-alpha · MTP | 2 | 18.798 (18.761 to 18.836) | 7.097 (7.069 to 7.125) | 0.060 (0.060 to 0.061) | 11.700 (11.690 to 11.710) |
| 10K × 1 | Second request, without a pause | LWIE 0.41.0-alpha · default load | 2 | 15.479 (15.423 to 15.536) | 7.081 (7.045 to 7.118) | 0.080 (0.079 to 0.082) | 8.398 (8.378 to 8.418) |
| 100K × 1 | First request | llama.cpp | 2 | 217.456 (216.515 to 218.397) | 168.238 (167.485 to 168.991) | 0.052 (0.051 to 0.053) | 49.218 (49.030 to 49.405) |
| 100K × 1 | First request | LWIE 0.41.0-alpha | 2 | 142.726 (141.778 to 143.673) | 98.375 (97.605 to 99.144) | 0.088 (0.083 to 0.093) | 44.348 (44.173 to 44.523) |
| 100K × 1 | First request | llama.cpp · MTP | 2 | 208.917 (207.955 to 209.879) | 185.730 (184.868 to 186.591) | 0.135 (0.130 to 0.141) | 23.187 (23.087 to 23.288) |
| 100K × 1 | First request | LWIE 0.41.0-alpha · MTP | 2 | 128.550 (128.086 to 129.015) | 110.470 (110.043 to 110.896) | 0.110 (0.103 to 0.117) | 18.079 (18.042 to 18.117) |
| 100K × 1 | First request | LWIE 0.41.0-alpha · default load | 2 | 112.646 (111.972 to 113.320) | 98.260 (97.621 to 98.899) | 0.156 (0.155 to 0.157) | 14.386 (14.351 to 14.421) |
| 100K × 1 | Second request, without a pause | llama.cpp | 2 | 217.437 (216.429 to 218.445) | 168.207 (167.404 to 169.010) | 0.049 (0.049 to 0.049) | 49.230 (49.024 to 49.435) |
| 100K × 1 | Second request, without a pause | LWIE 0.41.0-alpha | 2 | 142.586 (141.696 to 143.476) | 98.223 (97.506 to 98.939) | 0.087 (0.082 to 0.092) | 44.363 (44.190 to 44.536) |
| 100K × 1 | Second request, without a pause | llama.cpp · MTP | 2 | 208.785 (207.832 to 209.738) | 185.631 (184.770 to 186.493) | 0.107 (0.107 to 0.108) | 23.154 (23.062 to 23.245) |
| 100K × 1 | Second request, without a pause | LWIE 0.41.0-alpha · MTP | 2 | 128.541 (128.126 to 128.955) | 110.467 (110.084 to 110.851) | 0.092 (0.091 to 0.092) | 18.072 (18.041 to 18.103) |
| 100K × 1 | Second request, without a pause | LWIE 0.41.0-alpha · default load | 2 | 112.565 (111.881 to 113.250) | 98.213 (97.554 to 98.872) | 0.138 (0.137 to 0.139) | 14.352 (14.327 to 14.378) |
| 50K × 2 | First request | llama.cpp | 2 | 177.061 (176.381 to 177.741) | 126.027 (125.692 to 126.363) | 0.063 (0.061 to 0.065) | 51.034 (50.689 to 51.378) |
| 50K × 2 | First request | LWIE 0.41.0-alpha | 2 | 125.879 (125.309 to 126.448) | 80.977 (80.787 to 81.166) | 0.148 (0.128 to 0.169) | 44.902 (44.522 to 45.281) |
| 50K × 2 | First request | llama.cpp · MTP | 2 | 165.667 (165.193 to 166.140) | 138.730 (138.301 to 139.159) | 0.149 (0.139 to 0.160) | 26.937 (26.892 to 26.981) |
| 50K × 2 | First request | LWIE 0.41.0-alpha · MTP | 2 | 110.079 (109.774 to 110.385) | 81.035 (80.778 to 81.292) | 0.133 (0.121 to 0.144) | 29.043 (28.995 to 29.092) |
| 50K × 2 | Second request, without a pause | llama.cpp | 2 | 176.864 (176.397 to 177.332) | 125.866 (125.716 to 126.017) | 0.051 (0.050 to 0.051) | 50.998 (50.681 to 51.315) |
| 50K × 2 | Second request, without a pause | LWIE 0.41.0-alpha | 2 | 125.700 (125.201 to 126.200) | 80.835 (80.721 to 80.950) | 0.107 (0.074 to 0.139) | 44.865 (44.480 to 45.250) |
| 50K × 2 | Second request, without a pause | llama.cpp · MTP | 2 | 165.401 (165.146 to 165.657) | 138.500 (138.268 to 138.732) | 0.131 (0.131 to 0.132) | 26.902 (26.878 to 26.926) |
| 50K × 2 | Second request, without a pause | LWIE 0.41.0-alpha · MTP | 2 | 110.017 (109.750 to 110.284) | 80.944 (80.749 to 81.140) | 0.120 (0.119 to 0.121) | 29.071 (29.000 to 29.143) |
| 10K × 8 | First request | llama.cpp | 2 | 128.077 (128.064 to 128.091) | 75.116 (75.075 to 75.157) | 0.055 (0.055 to 0.055) | 52.962 (52.934 to 52.990) |
| 10K × 8 | First request | LWIE 0.41.0-alpha | 2 | 119.256 (118.987 to 119.526) | 56.795 (56.565 to 57.024) | 0.104 (0.093 to 0.114) | 62.462 (62.422 to 62.501) |
| 10K × 8 | First request | llama.cpp · MTP | 2 | 123.039 (122.956 to 123.121) | 81.955 (81.876 to 82.034) | 0.204 (0.203 to 0.204) | 41.085 (41.081 to 41.088) |
| 10K × 8 | First request | LWIE 0.41.0-alpha · MTP | 2 | 151.037 (151.030 to 151.043) | 57.077 (57.071 to 57.083) | 0.344 (0.343 to 0.345) | 93.956 (93.956 to 93.957) |
| 10K × 8 | Second request, without a pause | llama.cpp | 2 | 128.062 (128.048 to 128.077) | 75.101 (75.053 to 75.149) | 0.052 (0.052 to 0.053) | 52.962 (52.928 to 52.996) |
| 10K × 8 | Second request, without a pause | LWIE 0.41.0-alpha | 2 | 119.165 (118.966 to 119.365) | 56.694 (56.551 to 56.836) | 0.112 (0.090 to 0.133) | 62.472 (62.415 to 62.529) |
| 10K × 8 | Second request, without a pause | llama.cpp · MTP | 2 | 122.963 (122.925 to 123.001) | 81.881 (81.846 to 81.916) | 0.197 (0.197 to 0.197) | 41.082 (41.079 to 41.086) |
| 10K × 8 | Second request, without a pause | LWIE 0.41.0-alpha · MTP | 2 | 150.781 (150.698 to 150.864) | 56.828 (56.761 to 56.894) | 0.315 (0.314 to 0.317) | 93.950 (93.933 to 93.966) |

## Output parity

These outputs differ from the stock reference. Their timings stay out of every panel, and their attempts remain in the ledger. [PARITY-01](../../../.agents/investigations/parity-01.md) follows the 10K conversation.

| Input × lanes | Arm | Visit | Divergent rounds | First difference |
| --- | --- | --- | ---: | ---: |
| 10K × 1 conversation | LWIE 0.41.0-alpha · MTP | First request | 2 of 2 | token 770 |
| 10K × 1 conversation | LWIE 0.41.0-alpha · MTP | Second request, without a pause | 2 of 2 | token 770 |

## Single-request generation

**Figure 1.** Generation starts at the first output. Each response contributes 1,023 intervals.

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/01-single-request-generation-mtp-off.csv) · [Coverage](data/results/figures/first/01-single-request-generation-mtp-off.missing.json) · [SVG](data/results/figures/first/01-single-request-generation-mtp-off.svg)

![Single-request generation · First request · MTP off](data/results/figures/first/01-single-request-generation-mtp-off.png)

At 110,000 input tokens and one request, llama.cpp gives 19.96 tokens/s and LWIE 0.41.0-alpha gives 22.40 tokens/s.

**MTP on** · [CSV](data/results/figures/first/01-single-request-generation-mtp-on.csv) · [Coverage](data/results/figures/first/01-single-request-generation-mtp-on.missing.json) · [SVG](data/results/figures/first/01-single-request-generation-mtp-on.svg)

![Single-request generation · First request · MTP on](data/results/figures/first/01-single-request-generation-mtp-on.png)

At 110,000 input tokens and one request, llama.cpp · MTP gives 41.88 tokens/s and LWIE 0.41.0-alpha · MTP gives 54.15 tokens/s.

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/01-single-request-generation-mtp-off.csv) · [Coverage](data/results/figures/reset/01-single-request-generation-mtp-off.missing.json) · [SVG](data/results/figures/reset/01-single-request-generation-mtp-off.svg)

![Single-request generation · Second request, without a pause · MTP off](data/results/figures/reset/01-single-request-generation-mtp-off.png)

At 110,000 input tokens and one request, llama.cpp gives 19.96 tokens/s and LWIE 0.41.0-alpha gives 22.39 tokens/s.

**MTP on** · [CSV](data/results/figures/reset/01-single-request-generation-mtp-on.csv) · [Coverage](data/results/figures/reset/01-single-request-generation-mtp-on.missing.json) · [SVG](data/results/figures/reset/01-single-request-generation-mtp-on.svg)

![Single-request generation · Second request, without a pause · MTP on](data/results/figures/reset/01-single-request-generation-mtp-on.png)

At 110,000 input tokens and one request, llama.cpp · MTP gives 41.93 tokens/s and LWIE 0.41.0-alpha · MTP gives 54.14 tokens/s.

</details>

## Single vs. parallel

**Figure 2.** One and two 50K requests share the same 51,200-position capacity per lane. The panels show generation and completed requests per hour.

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/02-single-vs-parallel-mtp-off.csv) · [Coverage](data/results/figures/first/02-single-vs-parallel-mtp-off.missing.json) · [SVG](data/results/figures/first/02-single-vs-parallel-mtp-off.svg)

![Single vs. parallel · First request · MTP off](data/results/figures/first/02-single-vs-parallel-mtp-off.png)

At 50,000 input tokens and two requests, llama.cpp gives 40.09 tokens/s and LWIE 0.41.0-alpha gives 45.57 tokens/s.

**MTP on** · [CSV](data/results/figures/first/02-single-vs-parallel-mtp-on.csv) · [Coverage](data/results/figures/first/02-single-vs-parallel-mtp-on.missing.json) · [SVG](data/results/figures/first/02-single-vs-parallel-mtp-on.svg)

![Single vs. parallel · First request · MTP on](data/results/figures/first/02-single-vs-parallel-mtp-on.png)

At 50,000 input tokens and two requests, llama.cpp · MTP gives 75.96 tokens/s and LWIE 0.41.0-alpha · MTP gives 70.45 tokens/s.

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/02-single-vs-parallel-mtp-off.csv) · [Coverage](data/results/figures/reset/02-single-vs-parallel-mtp-off.missing.json) · [SVG](data/results/figures/reset/02-single-vs-parallel-mtp-off.svg)

![Single vs. parallel · Second request, without a pause · MTP off](data/results/figures/reset/02-single-vs-parallel-mtp-off.png)

At 50,000 input tokens and two requests, llama.cpp gives 40.12 tokens/s and LWIE 0.41.0-alpha gives 45.61 tokens/s.

**MTP on** · [CSV](data/results/figures/reset/02-single-vs-parallel-mtp-on.csv) · [Coverage](data/results/figures/reset/02-single-vs-parallel-mtp-on.missing.json) · [SVG](data/results/figures/reset/02-single-vs-parallel-mtp-on.svg)

![Single vs. parallel · Second request, without a pause · MTP on](data/results/figures/reset/02-single-vs-parallel-mtp-on.png)

At 50,000 input tokens and two requests, llama.cpp · MTP gives 76.05 tokens/s and LWIE 0.41.0-alpha · MTP gives 70.38 tokens/s.

</details>

## Full-request speedup

**Figure 3.** The stock llama.cpp request time with MTP off, at the same input length, capacity and visit, divided by each request time. The MTP-on panels use that same reference.

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/03-full-request-speedup-mtp-off.csv) · [Coverage](data/results/figures/first/03-full-request-speedup-mtp-off.missing.json) · [SVG](data/results/figures/first/03-full-request-speedup-mtp-off.svg)

![Full-request speedup · First request · MTP off](data/results/figures/first/03-full-request-speedup-mtp-off.png)

At 110,000 input tokens and one request, llama.cpp gives 1.00× and LWIE 0.41.0-alpha gives 1.52×.

**MTP on** · [CSV](data/results/figures/first/03-full-request-speedup-mtp-on.csv) · [Coverage](data/results/figures/first/03-full-request-speedup-mtp-on.missing.json) · [SVG](data/results/figures/first/03-full-request-speedup-mtp-on.svg)

![Full-request speedup · First request · MTP on](data/results/figures/first/03-full-request-speedup-mtp-on.png)

At 110,000 input tokens and one request, llama.cpp · MTP gives 1.03× and LWIE 0.41.0-alpha · MTP gives 1.67×.

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/03-full-request-speedup-mtp-off.csv) · [Coverage](data/results/figures/reset/03-full-request-speedup-mtp-off.missing.json) · [SVG](data/results/figures/reset/03-full-request-speedup-mtp-off.svg)

![Full-request speedup · Second request, without a pause · MTP off](data/results/figures/reset/03-full-request-speedup-mtp-off.png)

At 110,000 input tokens and one request, llama.cpp gives 1.00× and LWIE 0.41.0-alpha gives 1.52×.

**MTP on** · [CSV](data/results/figures/reset/03-full-request-speedup-mtp-on.csv) · [Coverage](data/results/figures/reset/03-full-request-speedup-mtp-on.missing.json) · [SVG](data/results/figures/reset/03-full-request-speedup-mtp-on.svg)

![Full-request speedup · Second request, without a pause · MTP on](data/results/figures/reset/03-full-request-speedup-mtp-on.png)

At 110,000 input tokens and one request, llama.cpp · MTP gives 1.03× and LWIE 0.41.0-alpha · MTP gives 1.67×.

</details>

## Single-request prefill

**Figure 4.** The clock covers formatted input processing through synchronized logits in stock and through fused greedy selection in LWIE.

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/04-single-request-prefill-mtp-off.csv) · [Coverage](data/results/figures/first/04-single-request-prefill-mtp-off.missing.json) · [SVG](data/results/figures/first/04-single-request-prefill-mtp-off.svg)

![Single-request prefill · First request · MTP off](data/results/figures/first/04-single-request-prefill-mtp-off.png)

At 110,000 input tokens and one request, llama.cpp gives 565.68 tokens/s and LWIE 0.41.0-alpha gives 949.80 tokens/s.

**MTP on** · [CSV](data/results/figures/first/04-single-request-prefill-mtp-on.csv) · [Coverage](data/results/figures/first/04-single-request-prefill-mtp-on.missing.json) · [SVG](data/results/figures/first/04-single-request-prefill-mtp-on.svg)

![Single-request prefill · First request · MTP on](data/results/figures/first/04-single-request-prefill-mtp-on.png)

At 110,000 input tokens and one request, llama.cpp · MTP gives 511.92 tokens/s and LWIE 0.41.0-alpha · MTP gives 858.08 tokens/s.

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/04-single-request-prefill-mtp-off.csv) · [Coverage](data/results/figures/reset/04-single-request-prefill-mtp-off.missing.json) · [SVG](data/results/figures/reset/04-single-request-prefill-mtp-off.svg)

![Single-request prefill · Second request, without a pause · MTP off](data/results/figures/reset/04-single-request-prefill-mtp-off.png)

At 110,000 input tokens and one request, llama.cpp gives 566.03 tokens/s and LWIE 0.41.0-alpha gives 949.43 tokens/s.

**MTP on** · [CSV](data/results/figures/reset/04-single-request-prefill-mtp-on.csv) · [Coverage](data/results/figures/reset/04-single-request-prefill-mtp-on.missing.json) · [SVG](data/results/figures/reset/04-single-request-prefill-mtp-on.svg)

![Single-request prefill · Second request, without a pause · MTP on](data/results/figures/reset/04-single-request-prefill-mtp-on.png)

At 110,000 input tokens and one request, llama.cpp · MTP gives 511.92 tokens/s and LWIE 0.41.0-alpha · MTP gives 858.82 tokens/s.

</details>

## Parallel prefill

**Figure 5.** Input throughput uses the shared batch interval. LWIE records each lane's prefill and releases first outputs at a shared barrier.

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/05-parallel-prefill-mtp-off.csv) · [Coverage](data/results/figures/first/05-parallel-prefill-mtp-off.missing.json) · [SVG](data/results/figures/first/05-parallel-prefill-mtp-off.svg)

![Parallel prefill · First request · MTP off](data/results/figures/first/05-parallel-prefill-mtp-off.png)

At 50,000 input tokens and two requests, llama.cpp gives 793.49 tokens/s and LWIE 0.41.0-alpha gives 1,234.93 tokens/s.

**MTP on** · [CSV](data/results/figures/first/05-parallel-prefill-mtp-on.csv) · [Coverage](data/results/figures/first/05-parallel-prefill-mtp-on.missing.json) · [SVG](data/results/figures/first/05-parallel-prefill-mtp-on.svg)

![Parallel prefill · First request · MTP on](data/results/figures/first/05-parallel-prefill-mtp-on.png)

At 50,000 input tokens and two requests, llama.cpp · MTP gives 720.83 tokens/s and LWIE 0.41.0-alpha · MTP gives 1,234.05 tokens/s.

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/05-parallel-prefill-mtp-off.csv) · [Coverage](data/results/figures/reset/05-parallel-prefill-mtp-off.missing.json) · [SVG](data/results/figures/reset/05-parallel-prefill-mtp-off.svg)

![Parallel prefill · Second request, without a pause · MTP off](data/results/figures/reset/05-parallel-prefill-mtp-off.png)

At 50,000 input tokens and two requests, llama.cpp gives 794.60 tokens/s and LWIE 0.41.0-alpha gives 1,237.12 tokens/s.

**MTP on** · [CSV](data/results/figures/reset/05-parallel-prefill-mtp-on.csv) · [Coverage](data/results/figures/reset/05-parallel-prefill-mtp-on.missing.json) · [SVG](data/results/figures/reset/05-parallel-prefill-mtp-on.svg)

![Parallel prefill · Second request, without a pause · MTP on](data/results/figures/reset/05-parallel-prefill-mtp-on.png)

At 50,000 input tokens and two requests, llama.cpp · MTP gives 722.15 tokens/s and LWIE 0.41.0-alpha · MTP gives 1,235.45 tokens/s.

</details>

## End-to-end throughput

**Figure 6.** Completed requests per hour uses the loaded batch duration from arrival to delivery. The second request includes native reset.

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/06-end-to-end-throughput-mtp-off.csv) · [Coverage](data/results/figures/first/06-end-to-end-throughput-mtp-off.missing.json) · [SVG](data/results/figures/first/06-end-to-end-throughput-mtp-off.svg)

![End-to-end throughput · First request · MTP off](data/results/figures/first/06-end-to-end-throughput-mtp-off.png)

At 110,000 input tokens and one request, llama.cpp gives 14.65 completed requests/hour and LWIE 0.41.0-alpha gives 22.29 completed requests/hour.

**MTP on** · [CSV](data/results/figures/first/06-end-to-end-throughput-mtp-on.csv) · [Coverage](data/results/figures/first/06-end-to-end-throughput-mtp-on.missing.json) · [SVG](data/results/figures/first/06-end-to-end-throughput-mtp-on.svg)

![End-to-end throughput · First request · MTP on](data/results/figures/first/06-end-to-end-throughput-mtp-on.png)

At 110,000 input tokens and one request, llama.cpp · MTP gives 15.04 completed requests/hour and LWIE 0.41.0-alpha · MTP gives 24.48 completed requests/hour.

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/06-end-to-end-throughput-mtp-off.csv) · [Coverage](data/results/figures/reset/06-end-to-end-throughput-mtp-off.missing.json) · [SVG](data/results/figures/reset/06-end-to-end-throughput-mtp-off.svg)

![End-to-end throughput · Second request, without a pause · MTP off](data/results/figures/reset/06-end-to-end-throughput-mtp-off.png)

At 110,000 input tokens and one request, llama.cpp gives 14.66 completed requests/hour and LWIE 0.41.0-alpha gives 22.28 completed requests/hour.

**MTP on** · [CSV](data/results/figures/reset/06-end-to-end-throughput-mtp-on.csv) · [Coverage](data/results/figures/reset/06-end-to-end-throughput-mtp-on.missing.json) · [SVG](data/results/figures/reset/06-end-to-end-throughput-mtp-on.svg)

![End-to-end throughput · Second request, without a pause · MTP on](data/results/figures/reset/06-end-to-end-throughput-mtp-on.png)

At 110,000 input tokens and one request, llama.cpp · MTP gives 15.04 completed requests/hour and LWIE 0.41.0-alpha · MTP gives 24.49 completed requests/hour.

</details>

## Scalability

**Figure 7.** One, two, four and eight independent 10K requests share the 12,288-position capacity per lane.

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/07-scalability-mtp-off.csv) · [Coverage](data/results/figures/first/07-scalability-mtp-off.missing.json) · [SVG](data/results/figures/first/07-scalability-mtp-off.svg)

![Scalability · First request · MTP off](data/results/figures/first/07-scalability-mtp-off.png)

At 10,000 input tokens and eight requests, llama.cpp gives 154.53 tokens/s and LWIE 0.41.0-alpha gives 131.02 tokens/s.

**MTP on** · [CSV](data/results/figures/first/07-scalability-mtp-on.csv) · [Coverage](data/results/figures/first/07-scalability-mtp-on.missing.json) · [SVG](data/results/figures/first/07-scalability-mtp-on.svg)

![Scalability · First request · MTP on](data/results/figures/first/07-scalability-mtp-on.png)

At 10,000 input tokens and eight requests, llama.cpp · MTP gives 199.20 tokens/s and LWIE 0.41.0-alpha · MTP gives 87.10 tokens/s.

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/07-scalability-mtp-off.csv) · [Coverage](data/results/figures/reset/07-scalability-mtp-off.missing.json) · [SVG](data/results/figures/reset/07-scalability-mtp-off.svg)

![Scalability · Second request, without a pause · MTP off](data/results/figures/reset/07-scalability-mtp-off.png)

At 10,000 input tokens and eight requests, llama.cpp gives 154.53 tokens/s and LWIE 0.41.0-alpha gives 131.00 tokens/s.

**MTP on** · [CSV](data/results/figures/reset/07-scalability-mtp-on.csv) · [Coverage](data/results/figures/reset/07-scalability-mtp-on.missing.json) · [SVG](data/results/figures/reset/07-scalability-mtp-on.svg)

![Scalability · Second request, without a pause · MTP on](data/results/figures/reset/07-scalability-mtp-on.png)

At 10,000 input tokens and eight requests, llama.cpp · MTP gives 199.21 tokens/s and LWIE 0.41.0-alpha · MTP gives 87.11 tokens/s.

</details>

## Memory efficiency

**Figure 8.** The denominator is peak process RSS sampled during that visit's generation interval. Metal allocation is a separate quantity, compared in the [ordinary load](#ordinary-load).

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/08-memory-efficiency-mtp-off.csv) · [Coverage](data/results/figures/first/08-memory-efficiency-mtp-off.missing.json) · [SVG](data/results/figures/first/08-memory-efficiency-mtp-off.svg)

![Memory efficiency · First request · MTP off](data/results/figures/first/08-memory-efficiency-mtp-off.png)

At 110,000 input tokens and one request, llama.cpp gives 1.51 tokens/s/GiB and LWIE 0.41.0-alpha gives 3.21 tokens/s/GiB.

**MTP on** · [CSV](data/results/figures/first/08-memory-efficiency-mtp-on.csv) · [Coverage](data/results/figures/first/08-memory-efficiency-mtp-on.missing.json) · [SVG](data/results/figures/first/08-memory-efficiency-mtp-on.svg)

![Memory efficiency · First request · MTP on](data/results/figures/first/08-memory-efficiency-mtp-on.png)

At 110,000 input tokens and one request, llama.cpp · MTP gives 2.97 tokens/s/GiB and LWIE 0.41.0-alpha · MTP gives 7.45 tokens/s/GiB.

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/08-memory-efficiency-mtp-off.csv) · [Coverage](data/results/figures/reset/08-memory-efficiency-mtp-off.missing.json) · [SVG](data/results/figures/reset/08-memory-efficiency-mtp-off.svg)

![Memory efficiency · Second request, without a pause · MTP off](data/results/figures/reset/08-memory-efficiency-mtp-off.png)

At 110,000 input tokens and one request, llama.cpp gives 1.51 tokens/s/GiB and LWIE 0.41.0-alpha gives 3.21 tokens/s/GiB.

**MTP on** · [CSV](data/results/figures/reset/08-memory-efficiency-mtp-on.csv) · [Coverage](data/results/figures/reset/08-memory-efficiency-mtp-on.missing.json) · [SVG](data/results/figures/reset/08-memory-efficiency-mtp-on.svg)

![Memory efficiency · Second request, without a pause · MTP on](data/results/figures/reset/08-memory-efficiency-mtp-on.png)

At 110,000 input tokens and one request, llama.cpp · MTP gives 2.98 tokens/s/GiB and LWIE 0.41.0-alpha · MTP gives 7.45 tokens/s/GiB.

</details>

## MTP acceptance

**Figure 10.** The plotted estimate pools accepted proposals over actual verification calls for the 10K code and prose workloads.

<details open>
<summary>First request</summary>

**MTP acceptance** · [CSV](data/results/figures/first/10-mtp-acceptance.csv) · [Coverage](data/results/figures/first/10-mtp-acceptance.missing.json) · [SVG](data/results/figures/first/10-mtp-acceptance.svg)

![MTP acceptance · First request · MTP acceptance](data/results/figures/first/10-mtp-acceptance.png)

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP acceptance** · [CSV](data/results/figures/reset/10-mtp-acceptance.csv) · [Coverage](data/results/figures/reset/10-mtp-acceptance.missing.json) · [SVG](data/results/figures/reset/10-mtp-acceptance.svg)

![MTP acceptance · Second request, without a pause · MTP acceptance](data/results/figures/reset/10-mtp-acceptance.png)

</details>

| Input | Arm | Visit | Rounds | Verifications | Proposed | Accepted | Rejected | Corrections | Bonuses | Accepted / proposed |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K × 1 | llama.cpp · MTP | First request | 2 | 410 | 1,638 | 1,638 | 0 | 0 | 408 | 100.0% |
| 10K × 1 | LWIE 0.41.0-alpha · MTP | First request | 2 | 412 | 1,644 | 1,636 | 8 | 2 | 408 | 99.5% |
| 10K × 1 | llama.cpp · MTP | Second request, without a pause | 2 | 410 | 1,638 | 1,638 | 0 | 0 | 408 | 100.0% |
| 10K × 1 | LWIE 0.41.0-alpha · MTP | Second request, without a pause | 2 | 412 | 1,644 | 1,636 | 8 | 2 | 408 | 99.5% |
| 10K × 1 prose | llama.cpp · MTP | First request | 2 | 804 | 3,210 | 1,242 | 1,968 | 708 | 96 | 38.7% |
| 10K × 1 prose | LWIE 0.41.0-alpha · MTP | First request | 2 | 920 | 3,674 | 1,128 | 2,546 | 842 | 76 | 30.7% |
| 10K × 1 prose | llama.cpp · MTP | Second request, without a pause | 2 | 804 | 3,210 | 1,242 | 1,968 | 708 | 96 | 38.7% |
| 10K × 1 prose | LWIE 0.41.0-alpha · MTP | Second request, without a pause | 2 | 920 | 3,674 | 1,128 | 2,546 | 842 | 76 | 30.7% |
| 10K × 1 conversation | llama.cpp · MTP | First request | 2 | 868 | 3,472 | 1,178 | 2,294 | 762 | 106 | 33.9% |
| 10K × 1 conversation | llama.cpp · MTP | Second request, without a pause | 2 | 868 | 3,472 | 1,178 | 2,294 | 762 | 106 | 33.9% |

## Ordinary load

What an application gets without choosing options. The llama.cpp arm with MTP proposes four tokens per step, the depth of the matched comparison, and other depths were not measured. 0.41.0-alpha finds the prediction head beside the model, drafts at a depth it chooses and holds the head in memory. Prefix copies are off here, which changes the [shared prompt blocks](method.md#arms) of a default load.

| Input | llama.cpp (s) | llama.cpp · MTP (s) | LWIE ordinary load (s) | LWIE generation (tokens/s) | LWIE Metal memory (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10K | 43.17 | 23.39 | 15.62 | 120.83 | 14.43 |
| 20K | 55.56 | 36.49 | 23.06 | 115.49 | 14.43 |
| 30K | 69.67 | 51.38 | 32.03 | 107.08 | 14.43 |
| 40K | 85.57 | 68.13 | 41.19 | 98.71 | 14.43 |
| 50K | 103.09 | 86.74 | 51.44 | 94.23 | 14.43 |
| 60K | 122.63 | 107.27 | 62.00 | 87.44 | 14.43 |
| 70K | 143.60 | 129.85 | 73.68 | 83.72 | 14.43 |
| 80K | 166.63 | 154.38 | 85.57 | 79.14 | 14.43 |
| 90K | 191.08 | 180.77 | 99.17 | 75.29 | 14.43 |
| 100K | 217.46 | 208.92 | 112.65 | 71.11 | 14.43 |
| 110K | 245.72 | 239.31 | 130.79 | 68.29 | 14.43 |

<details open>
<summary>First request</summary>

**Ordinary load** · [CSV](data/results/figures/first/default-prefill.csv) · [Coverage](data/results/figures/first/default-prefill.missing.json) · [SVG](data/results/figures/first/default-prefill.svg)

![Ordinary load · First request · Ordinary load](data/results/figures/first/default-prefill.png)

At 110,000 input tokens and one request, llama.cpp gives 565.68 tokens/s and llama.cpp · MTP gives 511.92 tokens/s and LWIE 0.41.0-alpha · default load gives 949.82 tokens/s.

**Ordinary load** · [CSV](data/results/figures/first/default-generation.csv) · [Coverage](data/results/figures/first/default-generation.missing.json) · [SVG](data/results/figures/first/default-generation.svg)

![Ordinary load · First request · Ordinary load](data/results/figures/first/default-generation.png)

At 110,000 input tokens and one request, llama.cpp gives 19.96 tokens/s and llama.cpp · MTP gives 41.88 tokens/s and LWIE 0.41.0-alpha · default load gives 68.29 tokens/s.

**Ordinary load** · [CSV](data/results/figures/first/default-request.csv) · [Coverage](data/results/figures/first/default-request.missing.json) · [SVG](data/results/figures/first/default-request.svg)

![Ordinary load · First request · Ordinary load](data/results/figures/first/default-request.png)

At 110,000 input tokens and one request, llama.cpp gives 14.65 completed requests/hour and llama.cpp · MTP gives 15.04 completed requests/hour and LWIE 0.41.0-alpha · default load gives 27.52 completed requests/hour.

**Ordinary load** · [CSV](data/results/figures/first/default-memory.csv) · [Coverage](data/results/figures/first/default-memory.missing.json) · [SVG](data/results/figures/first/default-memory.svg)

![Ordinary load · First request · Ordinary load](data/results/figures/first/default-memory.png)

At 110,000 input tokens and one request, LWIE 0.41.0-alpha · default load gives 14.43 GiB.

</details>

<details>
<summary>Second request, without a pause</summary>

**Ordinary load** · [CSV](data/results/figures/reset/default-prefill.csv) · [Coverage](data/results/figures/reset/default-prefill.missing.json) · [SVG](data/results/figures/reset/default-prefill.svg)

![Ordinary load · Second request, without a pause · Ordinary load](data/results/figures/reset/default-prefill.png)

At 110,000 input tokens and one request, llama.cpp gives 566.03 tokens/s and llama.cpp · MTP gives 511.92 tokens/s and LWIE 0.41.0-alpha · default load gives 949.65 tokens/s.

**Ordinary load** · [CSV](data/results/figures/reset/default-generation.csv) · [Coverage](data/results/figures/reset/default-generation.missing.json) · [SVG](data/results/figures/reset/default-generation.svg)

![Ordinary load · Second request, without a pause · Ordinary load](data/results/figures/reset/default-generation.png)

At 110,000 input tokens and one request, llama.cpp gives 19.96 tokens/s and llama.cpp · MTP gives 41.93 tokens/s and LWIE 0.41.0-alpha · default load gives 68.39 tokens/s.

**Ordinary load** · [CSV](data/results/figures/reset/default-request.csv) · [Coverage](data/results/figures/reset/default-request.missing.json) · [SVG](data/results/figures/reset/default-request.svg)

![Ordinary load · Second request, without a pause · Ordinary load](data/results/figures/reset/default-request.png)

At 110,000 input tokens and one request, llama.cpp gives 14.66 completed requests/hour and llama.cpp · MTP gives 15.04 completed requests/hour and LWIE 0.41.0-alpha · default load gives 27.52 completed requests/hour.

**Ordinary load** · [CSV](data/results/figures/reset/default-memory.csv) · [Coverage](data/results/figures/reset/default-memory.missing.json) · [SVG](data/results/figures/reset/default-memory.svg)

![Ordinary load · Second request, without a pause · Ordinary load](data/results/figures/reset/default-memory.png)

At 110,000 input tokens and one request, LWIE 0.41.0-alpha · default load gives 14.43 GiB.

</details>

## Evidence

| Study | Manifest | Ledger |
| --- | --- | --- |
| Single request | [Manifest](data/evidence/m5-omnicoder-v4/experiment.json) | [Ledger](data/evidence/m5-omnicoder-v4/runs.jsonl.gz) |
| Single request · ordinary load | [Manifest](data/evidence/m5-omnicoder-v4-served/experiment.json) | [Ledger](data/evidence/m5-omnicoder-v4-served/runs.jsonl.gz) |
| 50K · 1 or 2 requests | [Manifest](data/evidence/m5-omnicoder-v4-parallel-51200/experiment.json) | [Ledger](data/evidence/m5-omnicoder-v4-parallel-51200/runs.jsonl.gz) |
| 10K · 1 to 8 requests | [Manifest](data/evidence/m5-omnicoder-v4-scaling-12288/experiment.json) | [Ledger](data/evidence/m5-omnicoder-v4-scaling-12288/runs.jsonl.gz) |

- [Summary](data/results/summary.json) and [every value by arm and visit](data/results/cells.csv)
- [Evidence volumes](data/evidence/volumes.json), with the state of the machine around each process, and [checksums](data/SHA256SUMS)
- [Method](method.md) and [reproduction commands](reproduce.md)
