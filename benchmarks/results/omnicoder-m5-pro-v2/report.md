# LWIE v0.0.1 benchmark report

**OmniCoder-9B Q8_0 on Apple M5 Pro.** This report closes the v0.0.1 benchmark study. It compares loaded, greedy requests in the public LWIE Rust SDK and stock llama.cpp. The benchmark requires 1,024 output tokens per lane. The protocol checks the generated IDs and decoded bytes against the matching stock reference. First use and native reset are reported separately.

[Study and instruments](method.md) · [Reproduction commands](reproduce.md) · [Evidence and audit tables](#evidence-and-audit-tables) · [Issue #9](https://github.com/ddonofrio/lwie/issues/9)

## What the measurements show

These results use the first visit of each loaded coding request with MTP enabled.

- **10K prompt, eight matched rounds.** The median single request took 23.687 s in llama.cpp and 19.063 s in LWIE. Median generation rates were 77.534 and 88.635 tokens/s, respectively. [Timings and intervals](#observed-timings) · [Generation rates](#single-request-generation)
- **110K prompt, one round.** The single request took 243.484 s in llama.cpp and 150.747 s in LWIE. Generation rates were 41.301 and 69.975 tokens/s, respectively. [Generation rates](#single-request-generation) · [End-to-end throughput](#end-to-end-throughput)
- **Two concurrent 50K prompts, one round per lane count.** From one to two requests, aggregate generation went from 57.637 to 75.000 tokens/s in llama.cpp and from 79.562 to 78.046 tokens/s in LWIE. [Single vs. parallel](#single-vs-parallel)
- **Eight concurrent 10K prompts, one round per lane count.** From one to eight requests, aggregate generation went from 76.878 to 197.514 tokens/s in llama.cpp (2.57×) and from 84.135 to 86.844 tokens/s in LWIE (1.03×). [Scalability](#scalability)

The separate 10K conversation workload diverged from the stock token reference. [Conversation parity diagnostic](#conversation-parity-diagnostic)

## Scope

The test host was a Mac mini Mac17,16 · M5 Pro with a 15-core Apple M5 Pro CPU, a 16-core GPU, 24 GiB of unified memory, and macOS 27.2.1 (26B131). LWIE used Rust 1.100.1 and the Metal module. Stock llama.cpp used Apple Clang 21 and Metal. Each process loaded one target. Timings cover formatted IDs entering a ready model through generated output delivery. Model load is recorded separately. Results apply to these frozen inputs, capacities, builds and dispatch settings.

| Study | Input and lanes | Capacity per lane | Scored dates (UTC) | Cells per visit | Recorded visits |
| --- | --- | ---: | --- | ---: | ---: |
| Combined individual matrix | 10K–110K coding, 10K prose and interview | 131,072 | 2026-12-21 | 65 | 310 |
| Capacity-matched pair | 50K × 1 or 2 | 51,200 | 2026-12-21 | 8 | 16 |
| Capacity-matched scaling | 10K × 1, 2, 4 or 8 | 12,288 | 2026-12-21 | 16 | 32 |

The parent retained 228 visits, including 32 admission records, the original controls and eight matched rounds for 10K and 20K code. The short continuation added 82 visits in one matched round at 30K through 110K, including the earlier LWIE build at 100K and the 10K prose and interview MTP cases. The short ledger records 80 completed visits and two dialogue mismatches. The combined individual matrix contains 130 cells across first use and native reset. The two independent parallel studies contributed 48 visits in total, one matched round per workload. Each parallel study uses its own single-lane comparison at the same capacity.

## Figures

- [1. Single-request generation](#single-request-generation)
- [2. Single vs. parallel](#single-vs-parallel)
- [3. Full-request speedup](#full-request-speedup)
- [4. Single-request prefill](#single-request-prefill)
- [5. Parallel prefill](#parallel-prefill)
- [6. End-to-end throughput](#end-to-end-throughput)
- [7. Scalability](#scalability)
- [8. Memory efficiency](#memory-efficiency)
- [10. MTP acceptance](#mtp-acceptance)
- [11. Revision history](#revision-history)

## Observed timings

All panels are descriptive. The 10K and 20K code results summarize eight matched rounds with 95% paired bootstrap intervals. Cells with one round show a single observation for each mode and visit. An observed ratio compares those runs at the same workload and visit. Establishing a repeatable advantage requires more matched rounds. The original qualification decisions for the eight-round workloads remain in the audit tables. Time to first token uses the last of the first outputs in a batch.

The table selects single requests at 10K and 100K from the individual study, two 50K requests from the pair study, and eight 10K requests from the scaling study. Capacity is the context reservation per lane in positions.

| Input × lanes | Capacity per lane | Visit | Arm | Rounds | Request (s) | First token (s) | First output gap (s) | Generation (s) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10K × 1 | 131,072 | First use | llama.cpp | 8 | 43.647 [43.608, 43.697] | 9.597 [9.580, 9.609] | 0.038 [0.036, 0.040] | 34.048 [34.028, 34.086] |
| 10K × 1 | 131,072 | First use | LWIE v0.0.1 | 8 | 40.192 [40.133, 40.290] | 7.451 [7.443, 7.468] | 0.084 [0.066, 0.087] | 32.732 [32.688, 32.811] |
| 10K × 1 | 131,072 | First use | llama.cpp · MTP | 8 | 23.687 [23.661, 23.698] | 10.489 [10.484, 10.493] | 0.069 [0.067, 0.071] | 13.194 [13.186, 13.214] |
| 10K × 1 | 131,072 | First use | LWIE v0.0.1 · MTP | 8 | 19.063 [19.045, 19.313] | 7.524 [7.515, 7.586] | 0.072 [0.062, 0.080] | 11.542 [11.521, 11.749] |
| 10K × 1 | 131,072 | After native reset | llama.cpp | 8 | 44.833 [44.438, 44.878] | 10.829 [10.374, 10.863] | 0.034 [0.034, 0.035] | 34.012 [34.006, 34.037] |
| 10K × 1 | 131,072 | After native reset | LWIE v0.0.1 | 8 | 41.353 [41.299, 41.422] | 8.638 [8.549, 8.710] | 0.088 [0.083, 0.103] | 32.711 [32.702, 32.792] |
| 10K × 1 | 131,072 | After native reset | llama.cpp · MTP | 8 | 24.323 [24.004, 24.426] | 11.152 [10.865, 11.241] | 0.063 [0.063, 0.064] | 13.169 [13.157, 13.175] |
| 10K × 1 | 131,072 | After native reset | LWIE v0.0.1 · MTP | 8 | 20.284 [20.222, 20.679] | 8.227 [8.169, 8.455] | 0.060 [0.059, 0.060] | 12.065 [12.038, 12.216] |
| 100K × 1 | 131,072 | First use | llama.cpp | 1 | 221.373 | 171.387 | 0.053 | 49.986 |
| 100K × 1 | 131,072 | First use | LWIE v0.0.1 | 1 | 156.230 | 111.222 | 0.120 | 45.007 |
| 100K × 1 | 131,072 | First use | llama.cpp · MTP | 1 | 212.492 | 188.995 | 0.122 | 23.497 |
| 100K × 1 | 131,072 | First use | LWIE v0.0.1 · MTP | 1 | 132.537 | 118.119 | 0.090 | 14.417 |
| 100K × 1 | 131,072 | First use | Earlier LWIE | 1 | 148.640 | 103.780 | 0.097 | 44.859 |
| 100K × 1 | 131,072 | After native reset | llama.cpp | 1 | 221.712 | 171.747 | 0.049 | 49.964 |
| 100K × 1 | 131,072 | After native reset | LWIE v0.0.1 | 1 | 153.241 | 108.263 | 0.127 | 44.978 |
| 100K × 1 | 131,072 | After native reset | llama.cpp · MTP | 1 | 212.588 | 189.084 | 0.111 | 23.504 |
| 100K × 1 | 131,072 | After native reset | LWIE v0.0.1 · MTP | 1 | 129.569 | 115.303 | 0.075 | 14.264 |
| 100K × 1 | 131,072 | After native reset | Earlier LWIE | 1 | 150.831 | 105.925 | 0.097 | 44.906 |
| 50K × 2 | 51,200 | First use | llama.cpp | 1 | 179.513 | 127.841 | 0.055 | 51.672 |
| 50K × 2 | 51,200 | First use | LWIE v0.0.1 | 1 | 134.252 | 89.067 | 0.086 | 45.185 |
| 50K × 2 | 51,200 | First use | llama.cpp · MTP | 1 | 167.918 | 140.639 | 0.163 | 27.280 |
| 50K × 2 | 51,200 | First use | LWIE v0.0.1 · MTP | 1 | 114.134 | 87.917 | 0.132 | 26.215 |
| 50K × 2 | 51,200 | After native reset | llama.cpp | 1 | 180.142 | 128.508 | 0.051 | 51.634 |
| 50K × 2 | 51,200 | After native reset | LWIE v0.0.1 | 1 | 133.296 | 88.134 | 0.072 | 45.162 |
| 50K × 2 | 51,200 | After native reset | llama.cpp · MTP | 1 | 168.719 | 140.994 | 0.133 | 27.725 |
| 50K × 2 | 51,200 | After native reset | LWIE v0.0.1 · MTP | 1 | 111.229 | 85.739 | 0.105 | 25.488 |
| 10K × 8 | 12,288 | First use | llama.cpp | 1 | 129.560 | 75.869 | 0.053 | 53.692 |
| 10K × 8 | 12,288 | First use | LWIE v0.0.1 | 1 | 125.770 | 61.125 | 0.180 | 64.644 |
| 10K × 8 | 12,288 | First use | llama.cpp · MTP | 1 | 123.972 | 82.538 | 0.206 | 41.435 |
| 10K × 8 | 12,288 | First use | LWIE v0.0.1 · MTP | 1 | 154.493 | 60.252 | 0.344 | 94.238 |
| 10K × 8 | 12,288 | After native reset | llama.cpp | 1 | 129.817 | 76.232 | 0.053 | 53.585 |
| 10K × 8 | 12,288 | After native reset | LWIE v0.0.1 | 1 | 122.311 | 59.339 | 0.127 | 62.971 |
| 10K × 8 | 12,288 | After native reset | llama.cpp · MTP | 1 | 124.993 | 83.772 | 0.198 | 41.222 |
| 10K × 8 | 12,288 | After native reset | LWIE v0.0.1 · MTP | 1 | 150.267 | 58.861 | 0.311 | 91.402 |

## Model and MTP

The target is the Tesslate OmniCoder-9B Q8_0 GGUF and its tokenizer. MTP adds 15 Qwen3.5-9B prediction tensors from the Unsloth donor. Stock reads the combined GGUF. LWIE reads the original target plus the standalone head. The [weight identity record](../../omnicoder-mtp.md#what-was-verified) records the digests and the byte-for-byte match of all 427 target tensors and the 15 head tensors. Each full MTP step submits four proposals and the remaining budget sets the tail. Target corrections and bonus tokens are tracked separately from accepted proposals. Both engines use greedy target verification with lookup disabled.

## Conversation parity diagnostic

The 10K conversation workload diverged from the stock reference in both LWIE MTP visits. The first difference was at zero-based token index 770 and byte offset 3258, where stock emitted token 49813 and LWIE emitted token 29262. At that step, each MTP engine rejected its four proposals and emitted a token selected by its target verifier.

A separate LWIE replay with MTP disabled reproduced the LWIE MTP output across all 1,024 IDs and all decoded bytes in each visit. This shows the difference from stock also occurs without drafting.

An unscored probe reproduced each original greedy stream. With the same 10,000 prompt IDs and the same 770 preceding output IDs, the two candidate logits ranked in opposite order. Stock favored token 49813 by 0.00114059 logit units, and LWIE favored token 29262 by 0.00374413. Each engine reproduced its score bits on first use and after reset. The probe locates the difference at the candidate scores. The layer or operation that produced the score difference remains unresolved.

The report keeps both engines' dialogue visits as parity evidence and withholds their performance and MTP acceptance comparisons. [Replay and trace references](data/results/conversation-replay.json) · [Original short ledger](data/evidence/m5-omnicoder-v2-short/runs.jsonl.gz)

## Single-request generation

**Figure 1.** Generation starts at the first output. Each response contributes 1,023 intervals.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](data/results/figures/first/01-single-request-generation-mtp-off.csv) · [Coverage](data/results/figures/first/01-single-request-generation-mtp-off.missing.json) · [SVG](data/results/figures/first/01-single-request-generation-mtp-off.svg)

![Figure 1 · First use · MTP off](data/results/figures/first/01-single-request-generation-mtp-off.png)

At 110,000 input IDs per lane and 1 lane, generation (tokens/s) was llama.cpp 19.67 · LWIE v0.0.1 22.04 (one observation per mode).

**MTP on** · [CSV](data/results/figures/first/01-single-request-generation-mtp-on.csv) · [Coverage](data/results/figures/first/01-single-request-generation-mtp-on.missing.json) · [SVG](data/results/figures/first/01-single-request-generation-mtp-on.svg)

![Figure 1 · First use · MTP on](data/results/figures/first/01-single-request-generation-mtp-on.png)

At 110,000 input IDs per lane and 1 lane, generation (tokens/s) was llama.cpp · MTP 41.30 · LWIE v0.0.1 · MTP 69.98 (one observation per mode).

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](data/results/figures/reset/01-single-request-generation-mtp-off.csv) · [Coverage](data/results/figures/reset/01-single-request-generation-mtp-off.missing.json) · [SVG](data/results/figures/reset/01-single-request-generation-mtp-off.svg)

![Figure 1 · After native reset · MTP off](data/results/figures/reset/01-single-request-generation-mtp-off.png)

At 110,000 input IDs per lane and 1 lane, generation (tokens/s) was llama.cpp 19.67 · LWIE v0.0.1 22.05 (one observation per mode).

**MTP on** · [CSV](data/results/figures/reset/01-single-request-generation-mtp-on.csv) · [Coverage](data/results/figures/reset/01-single-request-generation-mtp-on.missing.json) · [SVG](data/results/figures/reset/01-single-request-generation-mtp-on.svg)

![Figure 1 · After native reset · MTP on](data/results/figures/reset/01-single-request-generation-mtp-on.png)

At 110,000 input IDs per lane and 1 lane, generation (tokens/s) was llama.cpp · MTP 41.33 · LWIE v0.0.1 · MTP 70.06 (one observation per mode).

</details>

## Single vs. parallel

**Figure 2.** One and two 50K requests share the same 51,200-position capacity per lane. The panels show generation and completed requests per hour.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](parallel-data/results/pair/first/02-single-vs-parallel-mtp-off.csv) · [Coverage](parallel-data/results/pair/first/02-single-vs-parallel-mtp-off.missing.json) · [SVG](parallel-data/results/pair/first/02-single-vs-parallel-mtp-off.svg)

![Figure 2 · First use · MTP off](parallel-data/results/pair/first/02-single-vs-parallel-mtp-off.png)

At 50,000 input IDs per lane and 2 lanes, generation (tokens/s) was llama.cpp 39.60 · LWIE v0.0.1 45.28 (one observation per mode).

**MTP on** · [CSV](parallel-data/results/pair/first/02-single-vs-parallel-mtp-on.csv) · [Coverage](parallel-data/results/pair/first/02-single-vs-parallel-mtp-on.missing.json) · [SVG](parallel-data/results/pair/first/02-single-vs-parallel-mtp-on.svg)

![Figure 2 · First use · MTP on](parallel-data/results/pair/first/02-single-vs-parallel-mtp-on.png)

At 50,000 input IDs per lane and 2 lanes, generation (tokens/s) was llama.cpp · MTP 75.00 · LWIE v0.0.1 · MTP 78.05 (one observation per mode).

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](parallel-data/results/pair/reset/02-single-vs-parallel-mtp-off.csv) · [Coverage](parallel-data/results/pair/reset/02-single-vs-parallel-mtp-off.missing.json) · [SVG](parallel-data/results/pair/reset/02-single-vs-parallel-mtp-off.svg)

![Figure 2 · After native reset · MTP off](parallel-data/results/pair/reset/02-single-vs-parallel-mtp-off.png)

At 50,000 input IDs per lane and 2 lanes, generation (tokens/s) was llama.cpp 39.62 · LWIE v0.0.1 45.30 (one observation per mode).

**MTP on** · [CSV](parallel-data/results/pair/reset/02-single-vs-parallel-mtp-on.csv) · [Coverage](parallel-data/results/pair/reset/02-single-vs-parallel-mtp-on.missing.json) · [SVG](parallel-data/results/pair/reset/02-single-vs-parallel-mtp-on.svg)

![Figure 2 · After native reset · MTP on](parallel-data/results/pair/reset/02-single-vs-parallel-mtp-on.png)

At 50,000 input IDs per lane and 2 lanes, generation (tokens/s) was llama.cpp · MTP 73.80 · LWIE v0.0.1 · MTP 80.27 (one observation per mode).

</details>

## Full-request speedup

**Figure 3.** Each ratio uses matched stock llama.cpp runs with MTP off at the same input length, capacity and visit. The MTP-on panels use that same denominator.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](data/results/figures/first/03-full-request-speedup-mtp-off.csv) · [Coverage](data/results/figures/first/03-full-request-speedup-mtp-off.missing.json) · [SVG](data/results/figures/first/03-full-request-speedup-mtp-off.svg)

![Figure 3 · First use · MTP off](data/results/figures/first/03-full-request-speedup-mtp-off.png)

At 110,000 input IDs per lane and 1 lane, full request speedup (×) was llama.cpp 1.00 · LWIE v0.0.1 1.42 (one observation per mode).

**MTP on** · [CSV](data/results/figures/first/03-full-request-speedup-mtp-on.csv) · [Coverage](data/results/figures/first/03-full-request-speedup-mtp-on.missing.json) · [SVG](data/results/figures/first/03-full-request-speedup-mtp-on.svg)

![Figure 3 · First use · MTP on](data/results/figures/first/03-full-request-speedup-mtp-on.png)

At 110,000 input IDs per lane and 1 lane, full request speedup (×) was llama.cpp · MTP 1.03 · LWIE v0.0.1 · MTP 1.66 (one observation per mode).

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](data/results/figures/reset/03-full-request-speedup-mtp-off.csv) · [Coverage](data/results/figures/reset/03-full-request-speedup-mtp-off.missing.json) · [SVG](data/results/figures/reset/03-full-request-speedup-mtp-off.svg)

![Figure 3 · After native reset · MTP off](data/results/figures/reset/03-full-request-speedup-mtp-off.png)

At 110,000 input IDs per lane and 1 lane, full request speedup (×) was llama.cpp 1.00 · LWIE v0.0.1 1.45 (one observation per mode).

**MTP on** · [CSV](data/results/figures/reset/03-full-request-speedup-mtp-on.csv) · [Coverage](data/results/figures/reset/03-full-request-speedup-mtp-on.missing.json) · [SVG](data/results/figures/reset/03-full-request-speedup-mtp-on.svg)

![Figure 3 · After native reset · MTP on](data/results/figures/reset/03-full-request-speedup-mtp-on.png)

At 110,000 input IDs per lane and 1 lane, full request speedup (×) was llama.cpp · MTP 1.03 · LWIE v0.0.1 · MTP 1.70 (one observation per mode).

</details>

## Single-request prefill

**Figure 4.** The clock covers formatted input processing through synchronized logits in stock and through fused greedy selection in LWIE.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](data/results/figures/first/04-single-request-prefill-mtp-off.csv) · [Coverage](data/results/figures/first/04-single-request-prefill-mtp-off.missing.json) · [SVG](data/results/figures/first/04-single-request-prefill-mtp-off.svg)

![Figure 4 · First use · MTP off](data/results/figures/first/04-single-request-prefill-mtp-off.png)

At 110,000 input IDs per lane and 1 lane, prefill (tokens/s) was llama.cpp 555.23 · LWIE v0.0.1 846.72 (one observation per mode).

**MTP on** · [CSV](data/results/figures/first/04-single-request-prefill-mtp-on.csv) · [Coverage](data/results/figures/first/04-single-request-prefill-mtp-on.missing.json) · [SVG](data/results/figures/first/04-single-request-prefill-mtp-on.svg)

![Figure 4 · First use · MTP on](data/results/figures/first/04-single-request-prefill-mtp-on.png)

At 110,000 input IDs per lane and 1 lane, prefill (tokens/s) was llama.cpp · MTP 502.94 · LWIE v0.0.1 · MTP 808.07 (one observation per mode).

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](data/results/figures/reset/04-single-request-prefill-mtp-off.csv) · [Coverage](data/results/figures/reset/04-single-request-prefill-mtp-off.missing.json) · [SVG](data/results/figures/reset/04-single-request-prefill-mtp-off.svg)

![Figure 4 · After native reset · MTP off](data/results/figures/reset/04-single-request-prefill-mtp-off.png)

At 110,000 input IDs per lane and 1 lane, prefill (tokens/s) was llama.cpp 552.87 · LWIE v0.0.1 864.54 (one observation per mode).

**MTP on** · [CSV](data/results/figures/reset/04-single-request-prefill-mtp-on.csv) · [Coverage](data/results/figures/reset/04-single-request-prefill-mtp-on.missing.json) · [SVG](data/results/figures/reset/04-single-request-prefill-mtp-on.svg)

![Figure 4 · After native reset · MTP on](data/results/figures/reset/04-single-request-prefill-mtp-on.png)

At 110,000 input IDs per lane and 1 lane, prefill (tokens/s) was llama.cpp · MTP 502.95 · LWIE v0.0.1 · MTP 824.99 (one observation per mode).

</details>

## Parallel prefill

**Figure 5.** Input throughput uses the shared batch interval. Stock batches prompt work. LWIE records each lane’s prefill and releases first outputs at a shared barrier.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](parallel-data/results/pair/first/05-parallel-prefill-mtp-off.csv) · [Coverage](parallel-data/results/pair/first/05-parallel-prefill-mtp-off.missing.json) · [SVG](parallel-data/results/pair/first/05-parallel-prefill-mtp-off.svg)

![Figure 5 · First use · MTP off](parallel-data/results/pair/first/05-parallel-prefill-mtp-off.png)

At 50,000 input IDs per lane and 2 lanes, prefill (tokens/s) was llama.cpp 782.23 · LWIE v0.0.1 1,122.76 (one observation per mode).

**MTP on** · [CSV](parallel-data/results/pair/first/05-parallel-prefill-mtp-on.csv) · [Coverage](parallel-data/results/pair/first/05-parallel-prefill-mtp-on.missing.json) · [SVG](parallel-data/results/pair/first/05-parallel-prefill-mtp-on.svg)

![Figure 5 · First use · MTP on](parallel-data/results/pair/first/05-parallel-prefill-mtp-on.png)

At 50,000 input IDs per lane and 2 lanes, prefill (tokens/s) was llama.cpp · MTP 711.07 · LWIE v0.0.1 · MTP 1,137.44 (one observation per mode).

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](parallel-data/results/pair/reset/05-parallel-prefill-mtp-off.csv) · [Coverage](parallel-data/results/pair/reset/05-parallel-prefill-mtp-off.missing.json) · [SVG](parallel-data/results/pair/reset/05-parallel-prefill-mtp-off.svg)

![Figure 5 · After native reset · MTP off](parallel-data/results/pair/reset/05-parallel-prefill-mtp-off.png)

At 50,000 input IDs per lane and 2 lanes, prefill (tokens/s) was llama.cpp 778.27 · LWIE v0.0.1 1,134.64 (one observation per mode).

**MTP on** · [CSV](parallel-data/results/pair/reset/05-parallel-prefill-mtp-on.csv) · [Coverage](parallel-data/results/pair/reset/05-parallel-prefill-mtp-on.missing.json) · [SVG](parallel-data/results/pair/reset/05-parallel-prefill-mtp-on.svg)

![Figure 5 · After native reset · MTP on](parallel-data/results/pair/reset/05-parallel-prefill-mtp-on.png)

At 50,000 input IDs per lane and 2 lanes, prefill (tokens/s) was llama.cpp · MTP 709.37 · LWIE v0.0.1 · MTP 1,166.36 (one observation per mode).

</details>

## End-to-end throughput

**Figure 6.** Completed requests per hour uses the loaded batch duration from arrival to delivery. The reset visit includes native reset.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](data/results/figures/first/06-end-to-end-throughput-mtp-off.csv) · [Coverage](data/results/figures/first/06-end-to-end-throughput-mtp-off.missing.json) · [SVG](data/results/figures/first/06-end-to-end-throughput-mtp-off.svg)

![Figure 6 · First use · MTP off](data/results/figures/first/06-end-to-end-throughput-mtp-off.png)

At 110,000 input IDs per lane and 1 lane, completed requests/hour was llama.cpp 14.39 · LWIE v0.0.1 20.42 (one observation per mode).

**MTP on** · [CSV](data/results/figures/first/06-end-to-end-throughput-mtp-on.csv) · [Coverage](data/results/figures/first/06-end-to-end-throughput-mtp-on.missing.json) · [SVG](data/results/figures/first/06-end-to-end-throughput-mtp-on.svg)

![Figure 6 · First use · MTP on](data/results/figures/first/06-end-to-end-throughput-mtp-on.png)

At 110,000 input IDs per lane and 1 lane, completed requests/hour was llama.cpp · MTP 14.79 · LWIE v0.0.1 · MTP 23.88 (one observation per mode).

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](data/results/figures/reset/06-end-to-end-throughput-mtp-off.csv) · [Coverage](data/results/figures/reset/06-end-to-end-throughput-mtp-off.missing.json) · [SVG](data/results/figures/reset/06-end-to-end-throughput-mtp-off.svg)

![Figure 6 · After native reset · MTP off](data/results/figures/reset/06-end-to-end-throughput-mtp-off.png)

At 110,000 input IDs per lane and 1 lane, completed requests/hour was llama.cpp 14.34 · LWIE v0.0.1 20.73 (one observation per mode).

**MTP on** · [CSV](data/results/figures/reset/06-end-to-end-throughput-mtp-on.csv) · [Coverage](data/results/figures/reset/06-end-to-end-throughput-mtp-on.missing.json) · [SVG](data/results/figures/reset/06-end-to-end-throughput-mtp-on.svg)

![Figure 6 · After native reset · MTP on](data/results/figures/reset/06-end-to-end-throughput-mtp-on.png)

At 110,000 input IDs per lane and 1 lane, completed requests/hour was llama.cpp · MTP 14.78 · LWIE v0.0.1 · MTP 24.33 (one observation per mode).

</details>

## Scalability

**Figure 7.** One, two, four and eight independent 10K requests share the 12,288-position capacity per lane. The one-lane control comes from this study.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](parallel-data/results/scale/first/07-scalability-mtp-off.csv) · [Coverage](parallel-data/results/scale/first/07-scalability-mtp-off.missing.json) · [SVG](parallel-data/results/scale/first/07-scalability-mtp-off.svg)

![Figure 7 · First use · MTP off](parallel-data/results/scale/first/07-scalability-mtp-off.png)

At 10,000 input IDs per lane and 8 lanes, generation (tokens/s) was llama.cpp 152.43 · LWIE v0.0.1 126.60 (one observation per mode).

**MTP on** · [CSV](parallel-data/results/scale/first/07-scalability-mtp-on.csv) · [Coverage](parallel-data/results/scale/first/07-scalability-mtp-on.missing.json) · [SVG](parallel-data/results/scale/first/07-scalability-mtp-on.svg)

![Figure 7 · First use · MTP on](parallel-data/results/scale/first/07-scalability-mtp-on.png)

At 10,000 input IDs per lane and 8 lanes, generation (tokens/s) was llama.cpp · MTP 197.51 · LWIE v0.0.1 · MTP 86.84 (one observation per mode).

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](parallel-data/results/scale/reset/07-scalability-mtp-off.csv) · [Coverage](parallel-data/results/scale/reset/07-scalability-mtp-off.missing.json) · [SVG](parallel-data/results/scale/reset/07-scalability-mtp-off.svg)

![Figure 7 · After native reset · MTP off](parallel-data/results/scale/reset/07-scalability-mtp-off.png)

At 10,000 input IDs per lane and 8 lanes, generation (tokens/s) was llama.cpp 152.73 · LWIE v0.0.1 129.96 (one observation per mode).

**MTP on** · [CSV](parallel-data/results/scale/reset/07-scalability-mtp-on.csv) · [Coverage](parallel-data/results/scale/reset/07-scalability-mtp-on.missing.json) · [SVG](parallel-data/results/scale/reset/07-scalability-mtp-on.svg)

![Figure 7 · After native reset · MTP on](parallel-data/results/scale/reset/07-scalability-mtp-on.png)

At 10,000 input IDs per lane and 8 lanes, generation (tokens/s) was llama.cpp · MTP 198.54 · LWIE v0.0.1 · MTP 89.54 (one observation per mode).

</details>

## Memory efficiency

**Figure 8.** The denominator is peak process RSS sampled during that visit’s generation interval. Metal allocation and whole-run RSS remain separate measurements.

<details open>
<summary>First use</summary>

**MTP off** · [CSV](data/results/figures/first/08-memory-efficiency-mtp-off.csv) · [Coverage](data/results/figures/first/08-memory-efficiency-mtp-off.missing.json) · [SVG](data/results/figures/first/08-memory-efficiency-mtp-off.svg)

![Figure 8 · First use · MTP off](data/results/figures/first/08-memory-efficiency-mtp-off.png)

At 110,000 input IDs per lane and 1 lane, generation (tokens/s/gib) was llama.cpp 1.49 · LWIE v0.0.1 100.84 (one observation per mode).

**MTP on** · [CSV](data/results/figures/first/08-memory-efficiency-mtp-on.csv) · [Coverage](data/results/figures/first/08-memory-efficiency-mtp-on.missing.json) · [SVG](data/results/figures/first/08-memory-efficiency-mtp-on.svg)

![Figure 8 · First use · MTP on](data/results/figures/first/08-memory-efficiency-mtp-on.png)

At 110,000 input IDs per lane and 1 lane, generation (tokens/s/gib) was llama.cpp · MTP 2.94 · LWIE v0.0.1 · MTP 11.05 (one observation per mode).

</details>

<details>
<summary>After native reset</summary>

**MTP off** · [CSV](data/results/figures/reset/08-memory-efficiency-mtp-off.csv) · [Coverage](data/results/figures/reset/08-memory-efficiency-mtp-off.missing.json) · [SVG](data/results/figures/reset/08-memory-efficiency-mtp-off.svg)

![Figure 8 · After native reset · MTP off](data/results/figures/reset/08-memory-efficiency-mtp-off.png)

At 110,000 input IDs per lane and 1 lane, generation (tokens/s/gib) was llama.cpp 1.49 · LWIE v0.0.1 83.97 (one observation per mode).

**MTP on** · [CSV](data/results/figures/reset/08-memory-efficiency-mtp-on.csv) · [Coverage](data/results/figures/reset/08-memory-efficiency-mtp-on.missing.json) · [SVG](data/results/figures/reset/08-memory-efficiency-mtp-on.svg)

![Figure 8 · After native reset · MTP on](data/results/figures/reset/08-memory-efficiency-mtp-on.png)

At 110,000 input IDs per lane and 1 lane, generation (tokens/s/gib) was llama.cpp · MTP 2.94 · LWIE v0.0.1 · MTP 11.06 (one observation per mode).

</details>

## MTP acceptance

**Figure 10.** The plotted estimate pools accepted proposals over actual verification calls for the 10K code and prose workloads.

<details open>
<summary>First use</summary>

**MTP acceptance** · [CSV](data/results/figures/first/10-mtp-acceptance.csv) · [Coverage](data/results/figures/first/10-mtp-acceptance.missing.json) · [SVG](data/results/figures/first/10-mtp-acceptance.svg)

![Figure 10 · First use · MTP acceptance](data/results/figures/first/10-mtp-acceptance.png)

</details>

<details>
<summary>After native reset</summary>

**MTP acceptance** · [CSV](data/results/figures/reset/10-mtp-acceptance.csv) · [Coverage](data/results/figures/reset/10-mtp-acceptance.missing.json) · [SVG](data/results/figures/reset/10-mtp-acceptance.svg)

![Figure 10 · After native reset · MTP acceptance](data/results/figures/reset/10-mtp-acceptance.png)

</details>

Counts pool the source visits per arm and content. The rounds column gives each sample count. Conversation belongs to the [parity diagnostic](#conversation-parity-diagnostic).

| Input | Visit | Arm | Rounds | Verifications | Proposed | Accepted | Rejected | Corrections | Bonuses | Accepted / proposed |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | First use | llama.cpp · MTP | 8 | 1,640 | 6,552 | 6,552 | 0 | 0 | 1,632 | 100.0% |
| Code | First use | LWIE v0.0.1 · MTP | 8 | 1,648 | 6,576 | 6,544 | 32 | 8 | 1,632 | 99.5% |
| Prose | First use | llama.cpp · MTP | 1 | 402 | 1,605 | 621 | 984 | 354 | 48 | 38.7% |
| Prose | First use | LWIE v0.0.1 · MTP | 1 | 460 | 1,837 | 564 | 1,273 | 421 | 38 | 30.7% |
| Code | After native reset | llama.cpp · MTP | 8 | 1,640 | 6,552 | 6,552 | 0 | 0 | 1,632 | 100.0% |
| Code | After native reset | LWIE v0.0.1 · MTP | 8 | 1,648 | 6,576 | 6,544 | 32 | 8 | 1,632 | 99.5% |
| Prose | After native reset | llama.cpp · MTP | 1 | 402 | 1,605 | 621 | 984 | 354 | 48 | 38.7% |
| Prose | After native reset | LWIE v0.0.1 · MTP | 1 | 460 | 1,837 | 564 | 1,273 | 421 | 38 | 30.7% |

## Revision history

**Figure 11.** The 100K comparison uses the earlier independent LWIE build and the v0.0.1 build under the same frozen workload and visit.

<details open>
<summary>First use</summary>

**Revision history** · [CSV](data/results/figures/first/11-revision-history.csv) · [Coverage](data/results/figures/first/11-revision-history.missing.json) · [SVG](data/results/figures/first/11-revision-history.svg)

![Figure 11 · First use · Revision history](data/results/figures/first/11-revision-history.png)

At 100,000 input IDs per lane and 1 lane, prefill (tokens/s) was Earlier LWIE 963.57 · LWIE v0.0.1 899.10 (one observation per mode).

</details>

<details>
<summary>After native reset</summary>

**Revision history** · [CSV](data/results/figures/reset/11-revision-history.csv) · [Coverage](data/results/figures/reset/11-revision-history.missing.json) · [SVG](data/results/figures/reset/11-revision-history.svg)

![Figure 11 · After native reset · Revision history](data/results/figures/reset/11-revision-history.png)

At 100,000 input IDs per lane and 1 lane, prefill (tokens/s) was Earlier LWIE 944.07 · LWIE v0.0.1 923.69 (one observation per mode).

</details>

## Evidence and audit tables

Each published point’s CSV identifies its source experiment, manifest and run IDs. The summaries retain per-arm sample counts, available intervals, paired effects and original qualification decisions. The ledgers retain control, warm-up, scored and unsupported visits. The checksummed evidence volumes supply the raw output, observations and individual lane clocks named by the ledgers.

| Study | Manifest | Full ledger | Summary |
| --- | --- | --- | --- |
| Original individual schedule | [Manifest](data/evidence/m5-omnicoder-v2/experiment.json) | [Ledger](data/evidence/m5-omnicoder-v2/runs.jsonl.gz) | [Summary](data/results/summary.json) |
| Short individual continuation | [Manifest](data/evidence/m5-omnicoder-v2-short/experiment.json) | [Ledger](data/evidence/m5-omnicoder-v2-short/runs.jsonl.gz) | [Summary](data/results/summary.json) |
| 50K pair | [Manifest](parallel-data/evidence/m5-omnicoder-v2-parallel-51200/experiment.json) | [Ledger](parallel-data/evidence/m5-omnicoder-v2-parallel-51200/runs.jsonl.gz) | [Summary](parallel-data/results/pair/summary.json) |
| 10K scaling | [Manifest](parallel-data/evidence/m5-omnicoder-v2-scaling-12288/experiment.json) | [Ledger](parallel-data/evidence/m5-omnicoder-v2-scaling-12288/runs.jsonl.gz) | [Summary](parallel-data/results/scale/summary.json) |

- [Original matrix cell table](data/results/cells.csv) and [figure index](data/results/index.md)
- [Parallel chart coverage inventory](parallel-data/results/coverage.json)
- [Original evidence volumes](data/evidence/volumes.json) and [checksums](data/SHA256SUMS)
- [Parallel evidence volumes](parallel-data/evidence/volumes.json) and [checksums](parallel-data/SHA256SUMS)
- [Pilot records](data/results/pilot/pilot-10k.csv) and [paired default qualification](data/results/qualification/summary.json)
- [Conversation parity replay](data/results/conversation-replay.json)
- [Timing definitions and limits](method.md#timing-definitions) and [offline and native commands](reproduce.md)
