# QWEN4-25 · Run a step that misses experts beside SSD reads

**Status.** Open · **Stage.** Prototype · **Scope.** Routed and shared experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels · **Opened.** 2026-12-24

## Reason

[Issue #52](https://github.com/ddonofrio/lwie/issues/52), part of [#41](https://github.com/ddonofrio/lwie/issues/41). The conversion times of [QWEN4-22](qwen4-22.md) come from commands that ran alone. In an engine, a block converts the experts it misses while the SSD fills others. The review of pull request 77 asked for this and proposed to run a missing expert in the file's order and convert it later.

## Explanation

| Field | Record |
| --- | --- |
| Observation | `tiles` gains 0.73 ms over the file's order at 8 rows and converts 26 experts in 0.34 ms, both measured alone |
| Mechanism | A conversion adds a dependent dispatch to each block that misses, and SSD reads take memory bandwidth from the pass |
| Competing explanation | Reads of 2 GB/s are under 1% of the bandwidth and cost nothing. Most blocks miss at most one expert, so the wait of its conversion is the cost, not its bytes |
| Prediction | With 26 misses at 8 rows, `tiles` converted before the block still beats the file's order. Converting beside the resident experts costs less than before the block. Reads at 2 GB/s add less than 2% to every arm |
| Control | The same step with none missing, and the file's order, which converts nothing |
| Inputs | Steps of 1, 4 and 8 rows with the shared expert, and 14 or 26 misses in 40 blocks at random. Three loads: no reads, up to 2 GB/s and as fast as the SSD gives them |
| Invariants | The outputs stay within the limits of the protocol, and each converted slot holds the bytes of the scalar order |
| Falsifier | The file's order is as fast as the best form of `tiles` at 8 rows with 26 misses |
| Measurement | The [protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md#next-measurements) |
| Decision | The layout and the place of the conversion go to [#54](https://github.com/ddonofrio/lwie/issues/54) |

## Evidence

- [Device program](../../modules/apple-m5-pro/qwen4/compute/tests/expert_pass_metal.swift), mode `beside`
- **Missing.** The run on the M5 Pro

## History

- 2026-12-24 · Opened with the record written before the run.

## Next step

Run `beside` on the M5 Pro.
