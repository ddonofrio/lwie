# PAIR-01 · Qualify the first projection cache and five-bit screen for ordinary pairs

**Status.** Inconclusive · **Stage.** Device test · **Scope.** Two sampled lanes of 10,000 prompt IDs, 51,200 positions each · **Opened.** 2026-12-21

## Reason

Version 0.0.1 enabled two techniques by default for a native session with exactly two sequences. The default needed evidence under the research method. Earlier reports name this experiment OMNI-M5-PAIR-01.

## Explanation

The first projection cache restores exact layer-zero rows when both lanes hit one of 256 slots. The five-bit screen spends 128,133,120 bytes on a tighter candidate bound for the recommended sampler and scores finalists at Q8_0.

Forty-four serialized processes compared both on, each alone and both off. All 88 visits and 176 lane outputs matched their references. Median joint generation fell from 35.911 s with both off to 34.637 s with both on. The paired savings were 1.297 s for both, 1.102 s for the screen alone and 0.219 s for the cache alone on first use.

The precision rule failed: measured noise reached 0.419 s against a 0.259 s limit for the combined change, and the cache-only comparison reversed direction in one round. The maintainer approved retaining both defaults on 21 December 2026 with the uncertainty recorded. Both lanes generated the same output sequence, which favors the cache unusually.

## Evidence

- [Report](../../benchmarks/results/paired-0.0.1/README.md) and [reproduction](../../benchmarks/results/paired-0.0.1/reproduce.md)
- [Defaults and switches](../../modules/apple-m5-pro/qwen3.5/compute/README.md#paired-generation-defaults), [device checks](../../modules/apple-m5-pro/qwen3.5/compute/DEVELOPMENT.md#check-paired-generation-defaults)
- Code: [first_projection.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/first_projection.rs), [paired_sampling.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/paired_sampling.rs)
- Development notes: [defaults](../notes/2026-12-21-paired-defaults.md), [qualification](../notes/2026-12-21-qualify-pairs.md). Pull requests [#14](https://github.com/ddonofrio/lwie/pull/14) and [#16](https://github.com/ddonofrio/lwie/pull/16)

## History

- 2026-12-21 · Measured. Inconclusive on precision. Defaults retained by maintainer decision.
- 2026-12-23 · Backfilled into the journal as PAIR-01.
- 2026-12-25 · The maintainer withdrew the speed report, because the GPU clock depends on what ran before a process. [Withdrawal](../notes/2026-12-25-withdraw-speed-reports.md) The decision about the defaults stays.

## Next step

Measure repeated blocks of paired decode with different lane outputs and an instrument that resolves the 0.2 s cache effect. Open it as PAIR-02.
