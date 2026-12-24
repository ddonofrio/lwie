# QWEN4-26 · Compare the expert pass with Splash's in one program

**Status.** Rejected · **Stage.** Device test · **Scope.** Routed and shared experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels · **Opened.** 2026-12-24

## Reason

[Issue #52](https://github.com/ddonofrio/lwie/issues/52), part of [#41](https://github.com/ddonofrio/lwie/issues/41). Splash's own benchmark gives its pass 2.35 ms at one row where ours takes 2.46 to 2.54. The two ran in different programs over different routes, so neither is shown to be faster.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash's rate for each byte is about 10% higher at 8 rows, in another program |
| Mechanism | The same routes, experts, encoder and rounds leave only the kernels and the layouts |
| Competing explanation | The difference comes from Splash's benchmark, which repeats one command over 256 experts of 16 layers |
| Prediction | At 4 to 8 rows `tiles-walk-split4-from1` takes at most the time of Splash's chained pass. At one row Splash's is faster by at most 5% |
| Control | Splash's `moe_expert_gguf_matrix_chained` from its own library at `4250b866`, twice in each round |
| Inputs | 1, 2, 3, 4, 5, 6 and 8 rows with the shared expert, over 8, 13, 16, 19, 22, 24 and 28 routed experts in a block |
| Invariants | Splash's output matches the scalar decoders within 5e-3, so its arguments and its repack are right |
| Falsifier | Splash's pass is faster at 4 or more rows by more than the noise |
| Measurement | The [protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md#against-splash) |
| Decision | The faster kernel at each row count. If Splash's wins at some, find which of its choices does it |

## Evidence

- [Device program](../../modules/apple-m5-pro/qwen4/compute/tests/expert_pass_metal.swift), mode `compare`
- [Results](../../modules/apple-m5-pro/qwen4/expert-pass.md#against-splash), two runs of 12 rounds. Raw logs stay on the maintainer's Mac, in `.build/qwen4-expert-evidence`

## History

- 2026-12-24 · Opened with the record written before the run.
- 2026-12-24 · Splash's output first failed the check at 5.8e-3, because our reference rounded only the hidden rows and Splash also rounds gate, up and the output. The limit stayed and the reference now rounds the same. The error is at most 3.9e-3.
- 2026-12-24 · Rejected. Splash's chained pass is faster from two rows, by 0.30 to 0.31 ms at 4 rows and 0.58 to 0.63 at 8, where the noise is below 0.1. At one row ours is faster by 0.05 to 0.12 ms. Without waits both take the same time at 8 rows, so chaining is the choice that wins. Against the two dispatches that Splash uses while experts stream from the SSD, the medians of ours are 1% to 7% lower up to 6 rows and level at 8. No pairs of a round were printed.

## Next step

[QWEN4-24](qwen4-24.md) chains both products without the copy. It is faster than Splash's two dispatches by 4% to 12% and stays 2% to 5% behind its chained pass from three rows.
