# SPEC-05 · Do passes of five and six rows at their own width beat paying for eight?

**Status.** Open · **Stage.** Device test · **Scope.** Exact passes of five and six rows, OmniCoder-9B Q8_0 on Apple M5 Pro · **Opened.** 2026-12-28

## Reason

[Issue #254](https://github.com/ddonofrio/lwie/issues/254). Prose with four drafts for each step is the one speed point where LWIE generates slower than llama.cpp in [report v4](../../benchmarks/results/omnicoder-m5-pro-v4/report.md): 37.26 against 40.30 tokens/s at 10,000 tokens. A follow-up of [SPEC-01](spec-01.md) and [SPEC-03](spec-03.md).

## Explanation

| Field | Record |
| --- | --- |
| Observation | A verification on prose takes 51.1 ms in LWIE and 40.3 in llama.cpp. The drafts take 8.7 and 22.8 |
| Mechanism | Four drafts and the anchor are five rows, and the narrowest pass that held them had eight columns. The products take 30.8 ms at four rows and 45.4 at eight, because the arithmetic binds there and not the read of the weights. Competing explanation: LWIE needs 460 verifications where llama.cpp needs 402, since fewer of its drafts are accepted |
| Prediction | The products take 31 to 34 ms at five rows, a verification 38 to 40, and prose 46 to 48 tokens/s with the drafts as they are |
| Limit of the gain | The read of the weights, about 29.7 ms |
| Control | The kernels of 4 and 8 rows in the same process. In whole replies, `main` and llama.cpp in mirrored order |
| Inputs | Every projection of the 32 layers and the vocabulary. The prose, conversation and code requests of report v4 at 10,000 tokens |
| Invariants | Every column keeps the bits of the single-position kernel. Tokens, state and memory stay the same |
| Falsifier | The products of five rows take over 41 ms. Then the pass saves under the 4.5 ms that a tie on prose needs |
| Measurement | `measure_multi_position_projections_in_place`, `measure_whole_passes_by_rows` and whole replies on the [steady testbed](../../benchmarks/steady.md). Only runs with its accepted verdict count |
| Decision | On by default if prose generates at least 5% faster than llama.cpp in every pair and code no slower than before |

The template of the exact kernels takes any number of positions, so both widths are instances of it. The matrix units keep eight and sixteen columns, and a pass that they run takes eight.

## Evidence

- [The kernels](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_q8.metal), [their shapes](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_q8.rs), [the choice of a width](../../modules/apple-m5-pro/qwen3.5/compute/src/speculate.rs) and [the checks](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_q8_check.rs)
- **Bits of five rows on the Mac, 2026-12-28.** Every column of every projection at 2, 4, 5, 8 and 16 rows equals the single-position kernel: 179,486,720 values, no difference.
- **Products on the Mac, 2026-12-28**, steady testbed, two processes, both accepted. Medians in ms. The five-row column holds the engine's shapes, and the others one shape for all layouts, as `rows:hold`:

| Process | 4 rows | 5 rows | 8 rows | 6 rows, `2:1` | 7 rows, `2:0` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 30.630 | 31.592 | 45.327 | 40.120 | 57.834 |
| 2 | 30.773 | 31.592 | 45.330 | 40.175 | 57.866 |

  Six rows gain from another shape in each layout: the fastest of each add up to about 34.4 ms. Seven rows cost more than eight in every shape, so a pass of seven rows keeps eight columns.

## History

- 2026-12-28 · The products of five rows take 31.6 ms, 13.7 less than at eight. The falsifier did not occur.
- 2026-12-28 · Opened.

## Next step

Check six rows with its own shapes, time whole passes and run the replies beside llama.cpp.
