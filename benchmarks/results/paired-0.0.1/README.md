# Paired generation on Apple M5 Pro

**21 December 2026 · LWIE 0.0.1 · OMNI-M5-PAIR-01.** Its speed report was [withdrawn](../README.md#speed-is-being-measured-again) on 25 December 2026.

**Decision.** Both techniques, first-layer projection reuse and the five-bit vocabulary screen, preserved the sampled IDs and stay on by default. The maintainer approved this on 21 December 2026 knowing that the precision rule left their speed effects **inconclusive**. The decision applies to the eligible native pair.

[Frozen manifest](data/manifest.json) · [Visit table](data/visits.csv) · [Statistics](data/summary.json) · [Raw traces](data/traces-001.tar.xz) · [Volume index](data/volumes.json) · [Checksums](data/SHA256SUMS) · [Reproduction](reproduce.md) · [PAIR-01](../../../.agents/investigations/pair-01.md)

## What ran

The [native harness](protocol/paired.rs) used one resident OmniCoder-9B Q8_0 and two sequence states of 51,200 positions, at [a8eb13d](https://github.com/ddonofrio/lwie/commit/a8eb13d0255e0100f3be0251149dcc1d5dc3f376). Each lane read its own coding prompt of 10,000 IDs and generated 1,024 with the recommended sampler, on first use and after reset. The [module defaults](../../../modules/apple-m5-pro/qwen3.5/compute/README.md#paired-generation-defaults) describe when both techniques run.

## Output checks

The [offline replay](protocol/qualify_pairs.py) verified 44 processes, 88 visits and 176 lane outputs. Every ID matched its reference and every lane reached its budget. On each default visit, 1,009 paired steps restored first-layer projections and the five-bit screen ran on all 1,023. The two lanes generated the same output sequence, which gives unusually frequent opportunities for reuse. Varied outputs need a separate workload.

## Memory

The screen requests a buffer of 128,133,120 bytes. With it, the Metal allocation was 128,139,264 bytes higher at readiness and after each visit.
