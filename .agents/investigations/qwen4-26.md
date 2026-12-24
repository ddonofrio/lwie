# QWEN4-26 · Compare the expert pass with Splash's in one program

**Status.** Open · **Stage.** Prototype · **Scope.** Routed and shared experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels · **Opened.** 2026-12-24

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
| Measurement | The [protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md#next-measurements) |
| Decision | The faster kernel at each row count. If Splash's wins at some, find which of its choices does it |

## Evidence

- [Device program](../../modules/apple-m5-pro/qwen4/compute/tests/expert_pass_metal.swift), mode `compare`
- **Missing.** The run on the M5 Pro

## History

- 2026-12-24 · Opened with the record written before the run.

## Next step

Run `compare` on the M5 Pro.
