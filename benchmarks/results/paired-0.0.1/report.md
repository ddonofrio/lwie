# Paired generation on Apple M5 Pro

**21 December 2026 · LWIE 0.0.1 · OMNI-M5-PAIR-01**

**Decision.** Both default techniques ran and preserved the sampled IDs. The combined configuration finished joint generation sooner in every measured round, both initially and after reset. The prespecified precision rule leaves the individual and combined performance effects **inconclusive**. The maintainer approved retaining both defaults on 21 December 2026 with this uncertainty recorded. The decision applies to the eligible native pair. Each speed claim remains subject to its own evidence.

[Visit table](data/visits.csv) · [Paired statistics](data/summary.json) · [Frozen manifest](data/manifest.json) · [Raw traces](data/traces-001.tar.xz) · [Volume index](data/volumes.json) · [Checksums](data/SHA256SUMS) · [Reproduction](reproduce.md)

## Question and scope

Does reusing first-layer projections or screening vocabulary candidates with a fifth bit save time in ordinary two-lane generation, independently and together? The [native harness](protocol/paired.rs) used a single resident OmniCoder-9B Q8_0 and two separately reset sequence states with 51,200 positions each. The two 10,000-ID coding prompts have distinct SHA-256 digests. Both requested the same highly repetitive output structure. Despite different prompts and lane seeds, the two lanes generated the **same output sequence**. This gives unusually frequent opportunities for reuse. Generalization to varied output distributions requires a separate workload.

The measured source is [a8eb13d](https://github.com/ddonofrio/lwie/commit/a8eb13d0255e0100f3be0251149dcc1d5dc3f376). Its tree is identical to [the merged 0.0.1 base](https://github.com/ddonofrio/lwie/commit/5f618bdbecd33383d7862dac5c0339b52b2c8852). The native pair uses the recommended sampler, temperature 0.6, top-k 20 and top-p 0.95. The [module defaults](../../../modules/apple-m5-pro/qwen3.5/compute/README.md#paired-generation-defaults) describe dispatch eligibility. The 131,072-position greedy SDK benchmark, MTP verification and HTTP delivery each have separate measurement scopes.

## What ran

The controller serialized 44 processes under a machine lock on AC power. It imposed 30 seconds of rest before each process. Eight identical baseline controls in mirrored order preceded four warm-ups and eight measured rounds of four configurations with balanced ordering. Each process generated 1,024 IDs per lane on first use and again after resetting both states. The [offline replay](protocol/qualify_pairs.py) verified all 88 visits and all 176 lane outputs. Every ID matched the corresponding reference. Every lane reached its budget.

The controller supplied switches only to disable techniques for comparison. The default arm used the native initializer. On each default visit, 1,009 paired steps restored first-layer projections and 14 saved rows. The five-bit screen ran on all 1,023 paired steps. The detailed table records switches, counts, output digests and memory for each visit. The additional screen buffer requests 128,133,120 bytes. With screening enabled, the Metal allocation counters were 128,139,264 bytes higher at readiness and after each visit.

## Times and throughput

Each cell gives a median over eight measured rounds. Joint generation starts after both first IDs are available. Aggregate throughput counts 2,046 intervals. Loaded execution includes both prompts and generation, with the reset charged to the second visit. Prompt processing runs in lane order.

| Configuration | First generation (s) | Reset generation (s) | First tokens/s | Reset tokens/s | First loaded (s) | Reset loaded (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both off | 35.911 | 35.865 | 56.974 | 57.048 | 50.669 | 52.440 |
| Projection cache | 35.712 | 35.664 | 57.292 | 57.369 | 50.459 | 52.280 |
| Five-bit screen | 34.846 | 34.807 | 58.715 | 58.781 | 49.556 | 51.306 |
| Both by default | 34.637 | 34.594 | 59.070 | 59.144 | 49.345 | 51.103 |

## Paired effects

Each entry is the median of round-by-round differences in joint generation time, in seconds. Positive values mean time saved. The brackets show paired bootstrap 95% intervals from 10,000 draws with seed 424242. Pairing happens before taking the median.

| Change | First savings [95% interval] | Reset savings [95% interval] | Faster rounds, first / reset |
| --- | ---: | ---: | ---: |
| Add cache to plain | 0.219 [0.192, 0.226] | 0.210 [0.183, 0.270] | 7/8 · 7/8 |
| Add screen to plain | 1.102 [1.027, 1.137] | 1.090 [1.053, 1.120] | 8/8 · 8/8 |
| Add both to plain | 1.297 [1.248, 1.316] | 1.291 [1.240, 1.339] | 8/8 · 8/8 |
| Add screen to cache | 1.089 [1.036, 1.113] | 1.081 [1.057, 1.136] | 8/8 · 8/8 |
| Add cache to screen | 0.183 [0.155, 0.251] | 0.217 [0.174, 0.236] | 8/8 · 8/8 |

The [method](../../../modules/research.md) requires all savings to be positive and the noise to fit both the 4-second budget and one fifth of the observed median gain. Noise takes the maximum of each arm's range and the greatest absolute deviation of paired differences from their median. The A/A controls passed the absolute bound. Their joint generation ranges were 0.680 s initially and 0.527 s after reset.

For the combined change, measured noise reached **0.419 s** against a **0.259 s** relative limit initially and **0.407 s** against **0.258 s** after reset. Each contrast exceeded its relative limit. The cache-only comparison also reversed direction in one round in each visit. The first-ID and loaded-time comparisons also remain inconclusive. The [complete statistics](data/summary.json) retain the ranges, individual paired differences, decisions and uncertainty.

A follow-up could measure repeated blocks of paired decode with matched inputs across configurations and different lane outputs. Predeclare a new protocol, check the timing resolution against the smaller cache effect and retain this run as its own experiment.
