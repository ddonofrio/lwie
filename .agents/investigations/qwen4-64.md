# QWEN4-64 · Can the choice of 512 blocks cost little more than reading its keys?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, ten attention blocks, 1 to 16 rows, 2,052 to 131,072 tokens · **Opened.** 2026-12-25

## Reason

[Issue #148](https://github.com/ddonofrio/lwie/issues/148). The first times of [QWEN4-44](qwen4-44.md) show that the choice is the largest part of the attention in a long context.

## Explanation

| Field | Record |
| --- | --- |
| Observation | At 32,000 tokens the scores of the ten blocks take 0.456 ms at 1 row, 1.586 at 4, 3.076 at 8 and 6.068 at 16, and the selection 0.127 to 0.249. At 4,000 tokens the scores take 0.086 to 0.343 and the selection 0.047 to 0.080 |
| Mechanism | A further row adds 0.37 ms for 82 million additions and products, about 0.2 of 10^12 a second, which is far below what the GPU can do. Reading 20 MB of keys takes 0.07 ms by bandwidth. In the first kernel every lane reads all the queries from the memory of its group, 2 KB for each row and block, and holds a whole key of 512 bytes. A lane that computes one of the 16 partial sums needs an eighth of each query, which fits in registers. Competing explanation: the rounded products and the order of the sums limit the arithmetic itself, and then another layout changes little |
| Prediction | The scores at 32,000 tokens and 8 rows take less than 1 ms, and less than 0.2 ms at 1 row. The selection takes about a third less at 32,000 tokens, with two turns in place of three |
| Limit of the gain | 3.0 ms a pass at 8 rows and 0.39 at 1 row, at 32,000 tokens |
| Control | The kernels before the change, built from the commit before and timed in the same turn with the same program |
| Inputs | Synthetic keys and queries, 4,000, 32,000 and 128,000 tokens |
| Invariants | The chosen blocks equal those of the reference with BF16 index keys exactly, so no output changes |
| Falsifier | The scores at 32,000 tokens and 8 rows take 1.5 ms or more |
| Measurement | `attention_time choice 6 4000 32000 128000` from [the timing](../../modules/apple-m5-pro/qwen4/compute/examples/attention_time.rs), in both builds, one after the other and back |
| Decision | Each form is the default at the rows and lengths where it wins by more than five times the noise in all rounds |

**If the scores still cost much more than their reads.** The matrix units can score with queries in BF16. The keys are BF16 already, so only the queries round. The exact kernel then scores again the blocks that the rounding leaves open. Metal gives no bound for the error of the matrix units, so the margin would need its own proof or a check that finds a wrong choice. That is why the exact form comes first.

## Evidence

- Code: [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/attention/choice.metal) and [their Rust side](../../modules/apple-m5-pro/qwen4/compute/src/attention/choice.rs)
- Tests: [the choice against a scalar one](../../modules/apple-m5-pro/qwen4/compute/tests/choice.rs)
- [The note](../../modules/apple-m5-pro/qwen4/attention.md#past-2051-tokens) with the design
- **Missing.** Every run on a Mac.

## History

- 2026-12-25 · Opened, with the figures of the turn on the Mac mini of 2026-12-24. The new kernels ran in the emulation of the lanes on the CPU. Rows of a tree and of a prompt choose the blocks of the scalar form at 2,064 to 131,060 tokens, with equal scores across the last place, and also when a few scores are far larger than the rest. That last test fails if the second search is taken out. Nothing was timed.

## Next step

The tests and the timing on the Mac mini.
