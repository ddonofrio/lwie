# PARALLEL-01 · Scale aggregate generation with concurrent native sequences

**Status.** Inconclusive · **Stage.** Device test · **Scope.** 1 to 8 lanes at 10K and 1 to 2 lanes at 50K · **Opened.** 2026-12-21

## Reason

The [stock comparison](stock-01.md) included two capacity-matched parallel studies. They showed that LWIE gains almost nothing from extra lanes while llama.cpp does.

## Explanation

One round per lane count, MTP on, first visit.

- 10K, one to eight requests: aggregate generation went from 76.878 to 197.514 tokens/s in llama.cpp (2.57×) and from 84.135 to 86.844 tokens/s in LWIE (1.03×).
- 50K, one to two requests: 57.637 to 75.000 tokens/s in llama.cpp and 79.562 to 78.046 tokens/s in LWIE.

All 48 parallel visits matched their per-lane reference IDs and bytes. The cause of the flat LWIE curve has not been studied. Candidate explanations to separate: the native session advances lanes with per-lane dispatches where stock batches rows, the eligible paired optimizations of [PAIR-01](pair-01.md) cover exactly two lanes, and attention readers are chosen per lane ([ATTN-02](attn-02.md)). The public SDK and the daemon serve one sequence per resident instance, so this result describes the native session only.

## Evidence

- [Report, scalability](../../benchmarks/results/omnicoder-m5-pro-v2/README.md) and [single vs. parallel](../../benchmarks/results/omnicoder-m5-pro-v2/README.md)
- [Parallel driver](../../benchmarks/results/omnicoder-m5-pro-v2/parallel/series.py) and [stock lane handling](../../benchmarks/results/omnicoder-m5-pro-v2/parallel/stock/README.md)
- [Sequence code](../../modules/apple-m5-pro/qwen3.5/compute/src/sequences.rs)
- **Missing.** Replication (n = 1 per lane count), a per-layer timing split by lane count, and any hypothesis record.

## History

- 2026-12-21 · Measured as part of the v0.0.1 study.
- 2026-12-23 · Backfilled into the journal as its own question.
- 2026-12-24 · [STOCK-02](stock-02.md) measured 0.5.0-alpha. Eight 10K lanes with MTP generate 87.06 tokens/s against 197.51 published for stock, so the gap remains. [Report](../../benchmarks/results/omnicoder-m5-pro-v3/README.md)
- 2026-12-26 · [STOCK-03](stock-03.md) measured both engines with MTP off: a pass of LWIE takes 39.9 ms with four requests of 10K and 61.1 ms with eight, against 42.4 and 51.8 ms in stock. `measure_multi_position_projections_in_place` at `a79cfe8e` puts most of that step in the products of the weights: 29.8, 29.8, 30.7, 45.4 and 89.2 ms at 1, 2, 4, 8 and 16 positions. The test ran once, outside the measuring rule. The other 6.6 ms of the step have no separate measurement.
- 2026-12-26 · [SPEC-03](spec-03.md) moves the products of eight rows to the matrix units. The step of eight requests of 10K falls to 49.7 ms, under stock's 51.8. [SPEC-04](spec-04.md) gives eight requests drafts in passes of sixteen rows: 235.6 tokens/s against 199.1.

## Next step

Profile one pass at 1, 2, 4 and 8 lanes with `LWIE_STEP_PROFILE=stages` and compare the per-lane cost with [SPEC-01](spec-01.md)'s multi-position pass costs. Reopen when the daemon serves more than one sequence, because the service result then matters to users.
