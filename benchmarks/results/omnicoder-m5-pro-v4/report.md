# LWIE 0.41.0-alpha benchmark report

**OmniCoder-9B Q8_0 on Apple M5 Pro.** This report compares LWIE 0.41.0-alpha with stock llama.cpp. Both engines ran side by side in every case, from the same [starting condition](method.md#starting-condition). It covers loaded, greedy requests through the public Rust SDK, with 1,024 output tokens per lane. Generated IDs and decoded bytes are checked against the stock llama.cpp reference.

[Method](method.md) · [Reproduction](reproduce.md) · [Evidence](#evidence) · [Issue #210](https://github.com/ddonofrio/lwie/issues/210)

## Single-request generation

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/01-single-request-generation-mtp-off.csv) · [Coverage](data/results/figures/first/01-single-request-generation-mtp-off.missing.json) · [SVG](data/results/figures/first/01-single-request-generation-mtp-off.svg)

![Single-request generation · First request · MTP off](data/results/figures/first/01-single-request-generation-mtp-off.png)

**MTP on** · [CSV](data/results/figures/first/01-single-request-generation-mtp-on.csv) · [Coverage](data/results/figures/first/01-single-request-generation-mtp-on.missing.json) · [SVG](data/results/figures/first/01-single-request-generation-mtp-on.svg)

![Single-request generation · First request · MTP on](data/results/figures/first/01-single-request-generation-mtp-on.png)

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/01-single-request-generation-mtp-off.csv) · [Coverage](data/results/figures/reset/01-single-request-generation-mtp-off.missing.json) · [SVG](data/results/figures/reset/01-single-request-generation-mtp-off.svg)

![Single-request generation · Second request, without a pause · MTP off](data/results/figures/reset/01-single-request-generation-mtp-off.png)

**MTP on** · [CSV](data/results/figures/reset/01-single-request-generation-mtp-on.csv) · [Coverage](data/results/figures/reset/01-single-request-generation-mtp-on.missing.json) · [SVG](data/results/figures/reset/01-single-request-generation-mtp-on.svg)

![Single-request generation · Second request, without a pause · MTP on](data/results/figures/reset/01-single-request-generation-mtp-on.png)

</details>

## Single vs. parallel

Two 50K requests at once.

Several requests at once run in the benchmark driver, and with MTP on through the joint loop of LWIE, changed only to hand over the tokens of each pass. The LWIE service still answers one request at a time. With MTP on, every LWIE point here uses adaptive drafts, the policy of its ordinary load: from the head and from repeated text. Its value at one request therefore differs from the single-request charts, which use four drafts. llama.cpp uses four per request, the only depth measured.

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/02-single-vs-parallel-mtp-off.csv) · [Coverage](data/results/figures/first/02-single-vs-parallel-mtp-off.missing.json) · [SVG](data/results/figures/first/02-single-vs-parallel-mtp-off.svg)

![Single vs. parallel · First request · MTP off](data/results/figures/first/02-single-vs-parallel-mtp-off.png)

**MTP on** · [CSV](data/results/figures/first/02-single-vs-parallel-mtp-on.csv) · [Coverage](data/results/figures/first/02-single-vs-parallel-mtp-on.missing.json) · [SVG](data/results/figures/first/02-single-vs-parallel-mtp-on.svg)

![Single vs. parallel · First request · MTP on](data/results/figures/first/02-single-vs-parallel-mtp-on.png)

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/02-single-vs-parallel-mtp-off.csv) · [Coverage](data/results/figures/reset/02-single-vs-parallel-mtp-off.missing.json) · [SVG](data/results/figures/reset/02-single-vs-parallel-mtp-off.svg)

![Single vs. parallel · Second request, without a pause · MTP off](data/results/figures/reset/02-single-vs-parallel-mtp-off.png)

**MTP on** · [CSV](data/results/figures/reset/02-single-vs-parallel-mtp-on.csv) · [Coverage](data/results/figures/reset/02-single-vs-parallel-mtp-on.missing.json) · [SVG](data/results/figures/reset/02-single-vs-parallel-mtp-on.svg)

![Single vs. parallel · Second request, without a pause · MTP on](data/results/figures/reset/02-single-vs-parallel-mtp-on.png)

</details>

## Full-request speedup

1× is llama.cpp with MTP off.

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/03-full-request-speedup-mtp-off.csv) · [Coverage](data/results/figures/first/03-full-request-speedup-mtp-off.missing.json) · [SVG](data/results/figures/first/03-full-request-speedup-mtp-off.svg)

![Full-request speedup · First request · MTP off](data/results/figures/first/03-full-request-speedup-mtp-off.png)

**MTP on** · [CSV](data/results/figures/first/03-full-request-speedup-mtp-on.csv) · [Coverage](data/results/figures/first/03-full-request-speedup-mtp-on.missing.json) · [SVG](data/results/figures/first/03-full-request-speedup-mtp-on.svg)

![Full-request speedup · First request · MTP on](data/results/figures/first/03-full-request-speedup-mtp-on.png)

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/03-full-request-speedup-mtp-off.csv) · [Coverage](data/results/figures/reset/03-full-request-speedup-mtp-off.missing.json) · [SVG](data/results/figures/reset/03-full-request-speedup-mtp-off.svg)

![Full-request speedup · Second request, without a pause · MTP off](data/results/figures/reset/03-full-request-speedup-mtp-off.png)

**MTP on** · [CSV](data/results/figures/reset/03-full-request-speedup-mtp-on.csv) · [Coverage](data/results/figures/reset/03-full-request-speedup-mtp-on.missing.json) · [SVG](data/results/figures/reset/03-full-request-speedup-mtp-on.svg)

![Full-request speedup · Second request, without a pause · MTP on](data/results/figures/reset/03-full-request-speedup-mtp-on.png)

</details>

## Single-request prefill

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/04-single-request-prefill-mtp-off.csv) · [Coverage](data/results/figures/first/04-single-request-prefill-mtp-off.missing.json) · [SVG](data/results/figures/first/04-single-request-prefill-mtp-off.svg)

![Single-request prefill · First request · MTP off](data/results/figures/first/04-single-request-prefill-mtp-off.png)

**MTP on** · [CSV](data/results/figures/first/04-single-request-prefill-mtp-on.csv) · [Coverage](data/results/figures/first/04-single-request-prefill-mtp-on.missing.json) · [SVG](data/results/figures/first/04-single-request-prefill-mtp-on.svg)

![Single-request prefill · First request · MTP on](data/results/figures/first/04-single-request-prefill-mtp-on.png)

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/04-single-request-prefill-mtp-off.csv) · [Coverage](data/results/figures/reset/04-single-request-prefill-mtp-off.missing.json) · [SVG](data/results/figures/reset/04-single-request-prefill-mtp-off.svg)

![Single-request prefill · Second request, without a pause · MTP off](data/results/figures/reset/04-single-request-prefill-mtp-off.png)

**MTP on** · [CSV](data/results/figures/reset/04-single-request-prefill-mtp-on.csv) · [Coverage](data/results/figures/reset/04-single-request-prefill-mtp-on.missing.json) · [SVG](data/results/figures/reset/04-single-request-prefill-mtp-on.svg)

![Single-request prefill · Second request, without a pause · MTP on](data/results/figures/reset/04-single-request-prefill-mtp-on.png)

</details>

## Parallel prefill

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/05-parallel-prefill-mtp-off.csv) · [Coverage](data/results/figures/first/05-parallel-prefill-mtp-off.missing.json) · [SVG](data/results/figures/first/05-parallel-prefill-mtp-off.svg)

![Parallel prefill · First request · MTP off](data/results/figures/first/05-parallel-prefill-mtp-off.png)

**MTP on** · [CSV](data/results/figures/first/05-parallel-prefill-mtp-on.csv) · [Coverage](data/results/figures/first/05-parallel-prefill-mtp-on.missing.json) · [SVG](data/results/figures/first/05-parallel-prefill-mtp-on.svg)

![Parallel prefill · First request · MTP on](data/results/figures/first/05-parallel-prefill-mtp-on.png)

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/05-parallel-prefill-mtp-off.csv) · [Coverage](data/results/figures/reset/05-parallel-prefill-mtp-off.missing.json) · [SVG](data/results/figures/reset/05-parallel-prefill-mtp-off.svg)

![Parallel prefill · Second request, without a pause · MTP off](data/results/figures/reset/05-parallel-prefill-mtp-off.png)

**MTP on** · [CSV](data/results/figures/reset/05-parallel-prefill-mtp-on.csv) · [Coverage](data/results/figures/reset/05-parallel-prefill-mtp-on.missing.json) · [SVG](data/results/figures/reset/05-parallel-prefill-mtp-on.svg)

![Parallel prefill · Second request, without a pause · MTP on](data/results/figures/reset/05-parallel-prefill-mtp-on.png)

</details>

## End-to-end throughput

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/06-end-to-end-throughput-mtp-off.csv) · [Coverage](data/results/figures/first/06-end-to-end-throughput-mtp-off.missing.json) · [SVG](data/results/figures/first/06-end-to-end-throughput-mtp-off.svg)

![End-to-end throughput · First request · MTP off](data/results/figures/first/06-end-to-end-throughput-mtp-off.png)

**MTP on** · [CSV](data/results/figures/first/06-end-to-end-throughput-mtp-on.csv) · [Coverage](data/results/figures/first/06-end-to-end-throughput-mtp-on.missing.json) · [SVG](data/results/figures/first/06-end-to-end-throughput-mtp-on.svg)

![End-to-end throughput · First request · MTP on](data/results/figures/first/06-end-to-end-throughput-mtp-on.png)

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/06-end-to-end-throughput-mtp-off.csv) · [Coverage](data/results/figures/reset/06-end-to-end-throughput-mtp-off.missing.json) · [SVG](data/results/figures/reset/06-end-to-end-throughput-mtp-off.svg)

![End-to-end throughput · Second request, without a pause · MTP off](data/results/figures/reset/06-end-to-end-throughput-mtp-off.png)

**MTP on** · [CSV](data/results/figures/reset/06-end-to-end-throughput-mtp-on.csv) · [Coverage](data/results/figures/reset/06-end-to-end-throughput-mtp-on.missing.json) · [SVG](data/results/figures/reset/06-end-to-end-throughput-mtp-on.svg)

![End-to-end throughput · Second request, without a pause · MTP on](data/results/figures/reset/06-end-to-end-throughput-mtp-on.png)

</details>

## Scalability

Several requests at once run in the benchmark driver, and with MTP on through the joint loop of LWIE, changed only to hand over the tokens of each pass. The LWIE service still answers one request at a time. With MTP on, every LWIE point here uses adaptive drafts, the policy of its ordinary load: from the head and from repeated text. Its value at one request therefore differs from the single-request charts, which use four drafts. llama.cpp uses four per request, the only depth measured.

<details open>
<summary>First request</summary>

**MTP off** · [CSV](data/results/figures/first/07-scalability-mtp-off.csv) · [Coverage](data/results/figures/first/07-scalability-mtp-off.missing.json) · [SVG](data/results/figures/first/07-scalability-mtp-off.svg)

![Scalability · First request · MTP off](data/results/figures/first/07-scalability-mtp-off.png)

**MTP on** · [CSV](data/results/figures/first/07-scalability-mtp-on.csv) · [Coverage](data/results/figures/first/07-scalability-mtp-on.missing.json) · [SVG](data/results/figures/first/07-scalability-mtp-on.svg)

![Scalability · First request · MTP on](data/results/figures/first/07-scalability-mtp-on.png)

</details>

<details>
<summary>Second request, without a pause</summary>

**MTP off** · [CSV](data/results/figures/reset/07-scalability-mtp-off.csv) · [Coverage](data/results/figures/reset/07-scalability-mtp-off.missing.json) · [SVG](data/results/figures/reset/07-scalability-mtp-off.svg)

![Scalability · Second request, without a pause · MTP off](data/results/figures/reset/07-scalability-mtp-off.png)

**MTP on** · [CSV](data/results/figures/reset/07-scalability-mtp-on.csv) · [Coverage](data/results/figures/reset/07-scalability-mtp-on.missing.json) · [SVG](data/results/figures/reset/07-scalability-mtp-on.svg)

![Scalability · Second request, without a pause · MTP on](data/results/figures/reset/07-scalability-mtp-on.png)

</details>

## MTP acceptance

At most four drafts per verification. The two conversations part at token 770, so both count up to there.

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
| 10K × 1 conversation | llama.cpp · MTP | First request | 2 | 658 | 2,632 | 880 | 1,752 | 584 | 74 | 33.4% |
| 10K × 1 conversation | LWIE 0.41.0-alpha · MTP | First request | 2 | 702 | 2,808 | 836 | 1,972 | 638 | 64 | 29.8% |
| 10K × 1 conversation | llama.cpp · MTP | Second request, without a pause | 2 | 658 | 2,632 | 880 | 1,752 | 584 | 74 | 33.4% |
| 10K × 1 conversation | LWIE 0.41.0-alpha · MTP | Second request, without a pause | 2 | 702 | 2,808 | 836 | 1,972 | 638 | 64 | 29.8% |

## Ordinary load

LWIE as an application loads it, without options. llama.cpp with MTP proposes four drafts.

| Input | llama.cpp (s) | llama.cpp · MTP (s) | LWIE ordinary load (s) | llama.cpp · MTP (tokens/s) | LWIE ordinary load (tokens/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10K | 43.17 | 23.39 | 15.62 | 78.76 | 120.83 |
| 20K | 55.56 | 36.49 | 23.06 | 72.67 | 115.49 |
| 30K | 69.67 | 51.38 | 32.03 | 67.48 | 107.08 |
| 40K | 85.57 | 68.13 | 41.19 | 62.85 | 98.71 |
| 50K | 103.09 | 86.74 | 51.44 | 58.86 | 94.23 |
| 60K | 122.63 | 107.27 | 62.00 | 55.20 | 87.44 |
| 70K | 143.60 | 129.85 | 73.68 | 51.97 | 83.72 |
| 80K | 166.63 | 154.38 | 85.57 | 49.03 | 79.14 |
| 90K | 191.08 | 180.77 | 99.17 | 46.46 | 75.29 |
| 100K | 217.46 | 208.92 | 112.65 | 44.12 | 71.11 |
| 110K | 245.72 | 239.31 | 130.79 | 41.88 | 68.29 |

<details open>
<summary>First request</summary>

**Ordinary load** · [CSV](data/results/figures/first/default-prefill.csv) · [Coverage](data/results/figures/first/default-prefill.missing.json) · [SVG](data/results/figures/first/default-prefill.svg)

![Ordinary load · First request · Ordinary load](data/results/figures/first/default-prefill.png)

**Ordinary load** · [CSV](data/results/figures/first/default-generation.csv) · [Coverage](data/results/figures/first/default-generation.missing.json) · [SVG](data/results/figures/first/default-generation.svg)

![Ordinary load · First request · Ordinary load](data/results/figures/first/default-generation.png)

**Ordinary load** · [CSV](data/results/figures/first/default-request.csv) · [Coverage](data/results/figures/first/default-request.missing.json) · [SVG](data/results/figures/first/default-request.svg)

![Ordinary load · First request · Ordinary load](data/results/figures/first/default-request.png)

</details>

<details>
<summary>Second request, without a pause</summary>

**Ordinary load** · [CSV](data/results/figures/reset/default-prefill.csv) · [Coverage](data/results/figures/reset/default-prefill.missing.json) · [SVG](data/results/figures/reset/default-prefill.svg)

![Ordinary load · Second request, without a pause · Ordinary load](data/results/figures/reset/default-prefill.png)

**Ordinary load** · [CSV](data/results/figures/reset/default-generation.csv) · [Coverage](data/results/figures/reset/default-generation.missing.json) · [SVG](data/results/figures/reset/default-generation.svg)

![Ordinary load · Second request, without a pause · Ordinary load](data/results/figures/reset/default-generation.png)

**Ordinary load** · [CSV](data/results/figures/reset/default-request.csv) · [Coverage](data/results/figures/reset/default-request.missing.json) · [SVG](data/results/figures/reset/default-request.svg)

![Ordinary load · Second request, without a pause · Ordinary load](data/results/figures/reset/default-request.png)

</details>

## Memory

The memory of the Mac that is wired while an engine generates, above what was wired before its process. Each value is the midpoint of its rounds, and the brackets hold both.

![Memory while generating](data/results/figures/memory.png)

| Input | Arm | First request, lowest (GiB) | Peak (GiB) | Second request, lowest (GiB) | Peak (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| 10,000 | llama.cpp | 12.58 (12.54 to 12.62) | 12.73 (12.64 to 12.82) | 12.57 (12.51 to 12.62) | 12.62 (12.62 to 12.62) |
| 10,000 | llama.cpp · MTP | 13.67 (13.60 to 13.74) | 13.73 (13.72 to 13.74) | 13.67 (13.61 to 13.74) | 13.69 (13.64 to 13.74) |
| 10,000 | LWIE 0.41.0-alpha | 13.26 (13.25 to 13.28) | 13.49 (13.36 to 13.61) | 13.26 (13.25 to 13.27) | 13.33 (13.27 to 13.38) |
| 10,000 | LWIE 0.41.0-alpha · MTP | 14.22 (14.17 to 14.28) | 14.39 (14.28 to 14.50) | 14.22 (14.17 to 14.28) | 14.39 (14.17 to 14.61) |
| 10,000 | LWIE 0.41.0-alpha · default load | 14.05 (13.92 to 14.17) | 14.34 (14.17 to 14.50) | 14.15 (14.13 to 14.17) | 14.38 (14.28 to 14.48) |
| 50,000 | llama.cpp | 12.62 (12.62 to 12.62) | 12.67 (12.62 to 12.72) | 12.62 (12.62 to 12.62) | 12.72 (12.72 to 12.73) |
| 50,000 | llama.cpp · MTP | 13.74 (13.73 to 13.74) | 13.80 (13.75 to 13.86) | 13.75 (13.74 to 13.76) | 13.81 (13.77 to 13.86) |
| 50,000 | LWIE 0.41.0-alpha | 13.27 (13.27 to 13.27) | 13.61 (13.61 to 13.61) | 13.27 (13.27 to 13.27) | 13.44 (13.27 to 13.61) |
| 50,000 | LWIE 0.41.0-alpha · MTP | 14.16 (14.16 to 14.17) | 14.50 (14.50 to 14.50) | 14.16 (14.16 to 14.16) | 14.21 (14.16 to 14.27) |
| 50,000 | LWIE 0.41.0-alpha · default load | 14.17 (14.17 to 14.17) | 14.50 (14.50 to 14.50) | 14.04 (13.92 to 14.16) | 14.19 (14.17 to 14.21) |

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
| 10K · 1 to 8 requests | 10K × 1 (LWIE 0.49.0-alpha) | 43.20 | 39.21 | -9.2% | +34.7% | +4.8% |
| 10K · 1 to 8 requests | 10K × 2 (LWIE 0.49.0-alpha) | 57.75 | 47.84 | -17.2% | +34.1% | +15.1% |
| 10K · 1 to 8 requests | 10K × 4 (LWIE 0.49.0-alpha) | 81.02 | 69.20 | -14.6% | +33.4% | +5.9% |
| 10K · 1 to 8 requests | 10K × 8 (LWIE 0.49.0-alpha) | 128.08 | 108.05 | -15.6% | +32.7% | +2.9% |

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
| Single request | 10K × 1 prose | 35.79 | 34.69 | -3.1% | +43.8% | -7.5% |
| 50K · 1 or 2 requests | 50K × 1 | 86.83 | 51.72 | -40.4% | +69.5% | +61.8% |
| 50K · 1 or 2 requests | 50K × 2 | 165.67 | 104.46 | -36.9% | +69.2% | +20.1% |
| 10K · 1 to 8 requests | 10K × 1 (LWIE 0.49.0-alpha) | 23.49 | 15.33 | -34.7% | +47.1% | +58.4% |
| 10K · 1 to 8 requests | 10K × 2 (LWIE 0.49.0-alpha) | 38.75 | 30.98 | -20.1% | +46.1% | +7.5% |
| 10K · 1 to 8 requests | 10K × 4 (LWIE 0.49.0-alpha) | 74.56 | 60.88 | -18.4% | +45.7% | +2.3% |
| 10K · 1 to 8 requests | 10K × 8 (LWIE 0.49.0-alpha) | 123.04 | 91.23 | -25.9% | +44.8% | +18.7% |

The rows named single request use four drafts in both engines. In the rows with 1 to 8 requests LWIE uses adaptive drafts, the policy of its ordinary load, and llama.cpp four per request, the only depth measured. Those LWIE rows come from later sessions, tied to these values by llama.cpp processes that ran beside them, within 0.7%. The 10K conversation is left out, because the two texts [part at token 770](#output-parity).

## Several requests, measured again

LWIE 0.49.0-alpha at [`006c8ea0`](https://github.com/ddonofrio/lwie/commit/006c8ea0858c443240ec6eb2ac01c260d9c38b89) gives the points of one to eight requests of 10K. It ran on 2026-12-27 and 2026-12-28, two processes for each point, and every output matched the stock reference. One llama.cpp process for each MTP setting ran on each day, within 1.0% of its published values. The later program does not measure memory or the interval between the first two tokens, so `cells.csv` leaves them empty for these points. This table keeps the values that they replace. Every other LWIE point comes from 0.41.0-alpha. With eight requests and MTP off, its generation is level with llama.cpp: the difference is +2.9%, and rounds of this study lie up to 2.9% apart.

| Input × lanes | Visit | Before | Now | Request, before / now (s) | Generation, before / now (tokens/s) |
| --- | --- | --- | --- | ---: | ---: |
| 10K × 1 | First request | LWIE 0.41.0-alpha | LWIE 0.49.0-alpha | 39.46 / 39.21 | 31.62 / 31.82 |
| 10K × 1 | Second request, without a pause | LWIE 0.41.0-alpha | LWIE 0.49.0-alpha | 39.42 / 39.16 | 31.61 / 31.84 |
| 10K × 1 | First request | LWIE 0.41.0-alpha · MTP | LWIE 0.49.0-alpha · MTP | 15.50 / 15.33 | 122.37 / 123.35 |
| 10K × 1 | Second request, without a pause | LWIE 0.41.0-alpha · MTP | LWIE 0.49.0-alpha · MTP | 15.45 / 15.32 | 122.65 / 123.45 |
| 10K × 2 | First request | LWIE 0.41.0-alpha | LWIE 0.49.0-alpha | 48.20 / 47.84 | 60.13 / 60.63 |
| 10K × 2 | Second request, without a pause | LWIE 0.41.0-alpha | LWIE 0.49.0-alpha | 47.96 / 47.82 | 60.44 / 60.62 |
| 10K × 2 | First request | LWIE 0.41.0-alpha · MTP | LWIE 0.49.0-alpha · MTP | 31.12 / 30.98 | 120.91 / 121.28 |
| 10K × 2 | Second request, without a pause | LWIE 0.41.0-alpha · MTP | LWIE 0.49.0-alpha · MTP | 31.05 / 30.94 | 121.12 / 121.30 |
| 10K × 4 | First request | LWIE 0.41.0-alpha | LWIE 0.49.0-alpha | 69.06 / 69.20 | 100.34 / 99.83 |
| 10K × 4 | Second request, without a pause | LWIE 0.41.0-alpha | LWIE 0.49.0-alpha | 69.00 / 68.98 | 100.31 / 100.30 |
| 10K × 4 | First request | LWIE 0.41.0-alpha · MTP | LWIE 0.49.0-alpha · MTP | 61.09 / 60.88 | 125.23 / 125.40 |
| 10K × 4 | Second request, without a pause | LWIE 0.41.0-alpha · MTP | LWIE 0.49.0-alpha · MTP | 60.84 / 60.85 | 125.54 / 125.39 |
| 10K × 8 | First request | LWIE 0.41.0-alpha | LWIE 0.49.0-alpha | 119.26 / 108.05 | 131.02 / 159.08 |
| 10K × 8 | Second request, without a pause | LWIE 0.41.0-alpha | LWIE 0.49.0-alpha | 119.17 / 108.14 | 131.00 / 158.68 |
| 10K × 8 | First request | LWIE 0.41.0-alpha · MTP | LWIE 0.49.0-alpha · MTP | 121.15 / 91.23 | 127.45 / 236.36 |
| 10K × 8 | Second request, without a pause | LWIE 0.41.0-alpha · MTP | LWIE 0.49.0-alpha · MTP | 120.99 / 91.12 | 127.34 / 236.56 |

## Scope

The test host was a Mac mini Mac17,16 · M5 Pro with a 15-core Apple M5 Pro CPU, a 16-core GPU, 24 GiB of unified memory and macOS 27.2.1 (26B131). It ran in High Power mode with its fan at the maximum. LWIE used rustc 1.100.1 (20ddd0171 2026-11-25), LLVM 23.1.5. Results apply to these frozen inputs, capacities, builds and settings. The Qwen3.5 engine and the SDK have the same code from this LWIE revision to 0.46.1-alpha, apart from the version number.

| Engine | Revision | Date (UTC) | Rounds |
| --- | --- | --- | ---: |
| llama.cpp | `7b923e60` | 2026-12-26 | 2 |
| LWIE 0.41.0-alpha | `a79cfe8e` | 2026-12-26 | 2 |
| LWIE 0.49.0-alpha, one to eight requests of 10K | `006c8ea0` | 2026-12-27 | 2 |
| LWIE 0.49.0-alpha, one to eight requests of 10K | `006c8ea0` | 2026-12-28 | 2 |

| Study | Experiment | Visits | Excluded | Divergent |
| --- | --- | ---: | ---: | ---: |
| Single request | `m5-omnicoder-v4` | 192 | 0 | 4 |
| 50K · 1 or 2 requests | `m5-omnicoder-v4-parallel-51200` | 32 | 0 | 0 |
| 10K · 1 to 8 requests | `m5-omnicoder-v4-scaling-12288` | 64 | 0 | 0 |
| Single request · ordinary load | `m5-omnicoder-v4-served` | 44 | 0 | 0 |

Each value is the midpoint of two rounds, unless its row or chart says otherwise.

## Observed timings

| Input × lanes | Visit | Arm | Rounds | Request (s) | First token (s) | Generation (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 10K × 1 | First request | llama.cpp | 2 | 43.168 (42.901 to 43.436) | 9.544 (9.476 to 9.613) | 33.624 (33.425 to 33.823) |
| 10K × 1 | First request | LWIE 0.41.0-alpha | 2 | 39.402 (39.254 to 39.550) | 7.152 (7.117 to 7.188) | 32.250 (32.137 to 32.362) |
| 10K × 1 | First request | llama.cpp · MTP, 4 drafts | 2 | 23.395 (23.318 to 23.471) | 10.405 (10.382 to 10.428) | 12.990 (12.936 to 13.043) |
| 10K × 1 | First request | LWIE 0.41.0-alpha · MTP, 4 drafts | 2 | 18.878 (18.821 to 18.936) | 7.176 (7.140 to 7.211) | 11.701 (11.679 to 11.723) |
| 10K × 1 | First request | LWIE 0.41.0-alpha · default load | 2 | 15.620 (15.501 to 15.739) | 7.153 (7.116 to 7.189) | 8.467 (8.385 to 8.550) |
| 10K × 1 | Second request, without a pause | llama.cpp | 2 | 43.072 (42.896 to 43.249) | 9.521 (9.483 to 9.558) | 33.552 (33.413 to 33.690) |
| 10K × 1 | Second request, without a pause | LWIE 0.41.0-alpha | 2 | 39.309 (39.171 to 39.447) | 7.058 (7.041 to 7.075) | 32.251 (32.130 to 32.372) |
| 10K × 1 | Second request, without a pause | llama.cpp · MTP, 4 drafts | 2 | 23.327 (23.256 to 23.397) | 10.368 (10.345 to 10.391) | 12.959 (12.911 to 13.006) |
| 10K × 1 | Second request, without a pause | LWIE 0.41.0-alpha · MTP, 4 drafts | 2 | 18.798 (18.761 to 18.836) | 7.097 (7.069 to 7.125) | 11.700 (11.690 to 11.710) |
| 10K × 1 | Second request, without a pause | LWIE 0.41.0-alpha · default load | 2 | 15.479 (15.423 to 15.536) | 7.081 (7.045 to 7.118) | 8.398 (8.378 to 8.418) |
| 100K × 1 | First request | llama.cpp | 2 | 217.456 (216.515 to 218.397) | 168.238 (167.485 to 168.991) | 49.218 (49.030 to 49.405) |
| 100K × 1 | First request | LWIE 0.41.0-alpha | 2 | 142.726 (141.778 to 143.673) | 98.375 (97.605 to 99.144) | 44.348 (44.173 to 44.523) |
| 100K × 1 | First request | llama.cpp · MTP, 4 drafts | 2 | 208.917 (207.955 to 209.879) | 185.730 (184.868 to 186.591) | 23.187 (23.087 to 23.288) |
| 100K × 1 | First request | LWIE 0.41.0-alpha · MTP, 4 drafts | 2 | 128.550 (128.086 to 129.015) | 110.470 (110.043 to 110.896) | 18.079 (18.042 to 18.117) |
| 100K × 1 | First request | LWIE 0.41.0-alpha · default load | 2 | 112.646 (111.972 to 113.320) | 98.260 (97.621 to 98.899) | 14.386 (14.351 to 14.421) |
| 100K × 1 | Second request, without a pause | llama.cpp | 2 | 217.437 (216.429 to 218.445) | 168.207 (167.404 to 169.010) | 49.230 (49.024 to 49.435) |
| 100K × 1 | Second request, without a pause | LWIE 0.41.0-alpha | 2 | 142.586 (141.696 to 143.476) | 98.223 (97.506 to 98.939) | 44.363 (44.190 to 44.536) |
| 100K × 1 | Second request, without a pause | llama.cpp · MTP, 4 drafts | 2 | 208.785 (207.832 to 209.738) | 185.631 (184.770 to 186.493) | 23.154 (23.062 to 23.245) |
| 100K × 1 | Second request, without a pause | LWIE 0.41.0-alpha · MTP, 4 drafts | 2 | 128.541 (128.126 to 128.955) | 110.467 (110.084 to 110.851) | 18.072 (18.041 to 18.103) |
| 100K × 1 | Second request, without a pause | LWIE 0.41.0-alpha · default load | 2 | 112.565 (111.881 to 113.250) | 98.213 (97.554 to 98.872) | 14.352 (14.327 to 14.378) |
| 50K × 2 | First request | llama.cpp | 2 | 177.061 (176.381 to 177.741) | 126.027 (125.692 to 126.363) | 51.034 (50.689 to 51.378) |
| 50K × 2 | First request | LWIE 0.41.0-alpha | 2 | 125.879 (125.309 to 126.448) | 80.977 (80.787 to 81.166) | 44.902 (44.522 to 45.281) |
| 50K × 2 | First request | llama.cpp · MTP, 4 drafts | 2 | 165.667 (165.193 to 166.140) | 138.730 (138.301 to 139.159) | 26.937 (26.892 to 26.981) |
| 50K × 2 | First request | LWIE 0.41.0-alpha · MTP, adaptive drafts | 2 | 104.461 (102.989 to 105.932) | 82.025 (80.759 to 83.292) | 22.435 (22.230 to 22.640) |
| 50K × 2 | Second request, without a pause | llama.cpp | 2 | 176.864 (176.397 to 177.332) | 125.866 (125.716 to 126.017) | 50.998 (50.681 to 51.315) |
| 50K × 2 | Second request, without a pause | LWIE 0.41.0-alpha | 2 | 125.700 (125.201 to 126.200) | 80.835 (80.721 to 80.950) | 44.865 (44.480 to 45.250) |
| 50K × 2 | Second request, without a pause | llama.cpp · MTP, 4 drafts | 2 | 165.401 (165.146 to 165.657) | 138.500 (138.268 to 138.732) | 26.902 (26.878 to 26.926) |
| 50K × 2 | Second request, without a pause | LWIE 0.41.0-alpha · MTP, adaptive drafts | 2 | 103.742 (102.809 to 104.676) | 81.452 (80.576 to 82.328) | 22.290 (22.233 to 22.348) |
| 10K × 8 | First request | llama.cpp | 2 | 128.077 (128.064 to 128.091) | 75.116 (75.075 to 75.157) | 52.962 (52.934 to 52.990) |
| 10K × 8 | First request | LWIE 0.49.0-alpha | 2 | 108.048 (107.642 to 108.453) | 56.598 (56.589 to 56.606) | 51.450 (51.053 to 51.847) |
| 10K × 8 | First request | llama.cpp · MTP, 4 drafts | 2 | 123.039 (122.956 to 123.121) | 81.955 (81.876 to 82.034) | 41.085 (41.081 to 41.088) |
| 10K × 8 | First request | LWIE 0.49.0-alpha · MTP, adaptive drafts | 2 | 91.230 (91.179 to 91.281) | 56.604 (56.582 to 56.627) | 34.626 (34.553 to 34.699) |
| 10K × 8 | Second request, without a pause | llama.cpp | 2 | 128.062 (128.048 to 128.077) | 75.101 (75.053 to 75.149) | 52.962 (52.928 to 52.996) |
| 10K × 8 | Second request, without a pause | LWIE 0.49.0-alpha | 2 | 108.141 (107.827 to 108.456) | 56.564 (56.521 to 56.607) | 51.577 (51.307 to 51.848) |
| 10K × 8 | Second request, without a pause | llama.cpp · MTP, 4 drafts | 2 | 122.963 (122.925 to 123.001) | 81.881 (81.846 to 81.916) | 41.082 (41.079 to 41.086) |
| 10K × 8 | Second request, without a pause | LWIE 0.49.0-alpha · MTP, adaptive drafts | 2 | 91.116 (91.106 to 91.127) | 56.520 (56.494 to 56.546) | 34.596 (34.581 to 34.612) |

## Output parity

These outputs differ from the stock reference. Their timings stay out of the charts ([PARITY-01](../../../.agents/investigations/parity-01.md)).

| Input × lanes | Arm | Visit | Divergent rounds | First difference |
| --- | --- | --- | ---: | ---: |
| 10K × 1 conversation | LWIE 0.41.0-alpha · MTP | First request | 2 of 2 | token 770 |
| 10K × 1 conversation | LWIE 0.41.0-alpha · MTP | Second request, without a pause | 2 of 2 | token 770 |

## Repeatability

The distance between the two rounds of each point, on the first request. Read a difference between the engines that is smaller than the largest distance of its metric as level.

| Metric | Points | Median | Largest | Largest at |
| --- | ---: | ---: | ---: | ---: |
| Request time | 82 | 0.8% | 2.9% | LWIE 0.41.0-alpha · MTP, 50K × 2 |
| Prefill | 82 | 0.8% | 3.1% | LWIE 0.41.0-alpha · MTP, 50K × 2 |
| Generation | 82 | 0.6% | 2.0% | LWIE 0.41.0-alpha · default load, 10K × 1 |

## The machine

Lowest and highest value over the accepted processes. The joint rows are the later session of several requests with MTP on, and the rows named again are the requests of the later revision.

| Engine | Request | Requests | GPU at the start (°C) | GPU clock (MHz) | Covered by the clock | Hottest GPU (°C) | Slowest fan (rpm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LWIE | First request | 94 | 30 to 65 | 1,619 to 1,620 | 93% to 99% | 83 to 96 | 4,890 to 4,896 |
| LWIE | Second request, without a pause | 94 | 30 to 65 | 1,620 to 1,620 | 91% to 100% | 85 to 98 | 4,890 to 4,895 |
| LWIE, again | First request | 16 | 59 to 65 | 1,620 to 1,620 | 89% to 98% | 84 to 94 | 4,890 to 4,895 |
| LWIE, again | Second request, without a pause | 16 | 59 to 65 | 1,620 to 1,620 | 92% to 99% | 86 to 96 | 4,890 to 4,895 |
| LWIE, joint | First request | 12 | 37 to 65 | 1,620 to 1,620 | 91% to 99% | 89 to 97 | 4,891 to 4,896 |
| LWIE, joint | Second request, without a pause | 12 | 37 to 65 | 1,620 to 1,620 | 95% to 99% | 94 to 98 | 4,891 to 4,894 |
| llama.cpp | First request | 72 | 36 to 65 | 1,619 to 1,620 | 74% to 100% | 77 to 89 | 4,889 to 4,894 |
| llama.cpp | Second request, without a pause | 72 | 36 to 65 | 1,619 to 1,620 | 77% to 100% | 81 to 88 | 4,889 to 4,895 |
| llama.cpp, again | First request | 4 | 31 to 63 | 1,620 to 1,620 | 78% to 99% | 74 to 84 | 4,891 to 4,894 |
| llama.cpp, again | Second request, without a pause | 4 | 31 to 63 | 1,620 to 1,620 | 79% to 99% | 82 to 86 | 4,891 to 4,892 |
| llama.cpp, joint | First request | 2 | 44 to 64 | 1,620 to 1,620 | 96% to 96% | 82 to 87 | 4,893 to 4,893 |
| llama.cpp, joint | Second request, without a pause | 2 | 44 to 64 | 1,620 to 1,620 | 98% to 99% | 86 to 88 | 4,891 to 4,894 |

## Excluded requests

No process of the main schedule broke a rule.

These joint processes broke a rule, left the results with both of their requests and ran again. Counting them would change no comparison.

| Input × lanes | Arm | Round | Request | Reason | Request time (s) | Generation (tokens/s) |
| --- | --- | --- | --- | --- | ---: | ---: |
| 10K × 8 | LWIE 0.41.0-alpha · MTP | 2 | First request | none in this request | 121.75 | 126.89 |
| 10K × 8 | LWIE 0.41.0-alpha · MTP | 2 | Second request, without a pause | the GPU reached 99 C | 121.39 | 127.27 |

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
