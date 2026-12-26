# QWEN4-25 · Run a step that misses experts beside SSD reads

**Status.** Confirmed · **Stage.** Device test · **Scope.** Routed and shared experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels. Confirmed for the layout only: the prediction on the place of the conversion failed · **Opened.** 2026-12-24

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
| Measurement | The [protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md#steps-that-miss-experts) |
| Decision | The layout and the place of the conversion go to [#54](https://github.com/ddonofrio/lwie/issues/54) |

## Evidence

- [Device program](../../modules/apple-m5-pro/qwen4/compute/tests/expert_pass_metal.swift), mode `beside`
- [Results](../../modules/apple-m5-pro/qwen4/expert-pass.md#steps-that-miss-experts), two runs of 12 rounds. Raw logs stay on the maintainer's Mac, in `.build/qwen4-expert-evidence`

## History

- 2026-12-24 · Opened with the record written before the run.
- 2026-12-24 · Confirmed for the layout, at 4 and 8 rows. With 26 misses at 8 rows, `tiles` converted before the block costs 0.38 to 0.43 ms and the file's order 0.70 to 0.72. Reads at 2 GB/s add at most 1.5%. One prediction failed: converting beside the resident experts costs more than before the block, 0.53 against 0.38 to 0.43. The form that the review proposed, a missing expert run in the file's order and converted beside down, is the cheapest, 0.25 to 0.28. At one row the file's order costs least.
- 2026-12-24 · The review of pull request 77 asked for a form that runs the missing expert in the file's order and converts it in a command after the step. The program has it. Prediction: at one row the step alone then costs at most 0.15 ms more than with none missing, against 0.25 to 0.29 when it converts beside down. Falsifier: the step alone saves less than the noise.
- 2026-12-24 · Two runs of that form. At one row the rounds spread too much to decide. At 4 rows the step alone costs 0.02 to 0.09 ms and both commands 0.23 to 0.28, against 0.10 to 0.16 beside down, so it pays only where the GPU is idle.

## Next step

Repeat the cheapest form in the engine, where the SSD and not the CPU writes the missing experts. Reopen if a step then misses more than 26 experts.
