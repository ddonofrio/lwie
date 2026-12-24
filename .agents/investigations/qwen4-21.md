# QWEN4-21 · Run all experts of a block in one dispatch

**Status.** Confirmed · **Stage.** Device test · **Scope.** Routed experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels · **Opened.** 2026-12-24

## Reason

[Issue #52](https://github.com/ddonofrio/lwie/issues/52), part of [#41](https://github.com/ddonofrio/lwie/issues/41). A block runs 9 experts at one row and about 29 at eight.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash runs 160 expert dispatches in a cycle, four for each block. A dispatch alone takes about 4 µs more than back to back |
| Mechanism | One dispatch for all experts keeps every core busy until its last threadgroups. One dispatch for each expert adds a start, and the encoder adds host time |
| Competing explanation | Dispatches without dependencies between them overlap on the GPU, so their starts hide behind each other |
| Prediction | One dispatch for each expert costs 1% to 10% more GPU time |
| Control | One dispatch for the gate and up products of all experts and one for all down products |
| Inputs | Sixteen experts of the real file and eight input rows, copied over a store of thousands of slots. A step runs 40 blocks, each with experts of its own |
| Invariants | Each result stays within the limits of the protocol against the scalar decoders of #47. All layouts take the same bytes, so the store holds the same number of experts |
| Falsifier | One dispatch for each expert is as fast as one for all |
| Measurement | The [protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md): GPU time of one command of 40 blocks, mirrored orders, a repeated control, at 1, 2, 4 and 8 rows |
| Decision | The fastest layout that passes goes to [#54](https://github.com/ddonofrio/lwie/issues/54) and [#53](https://github.com/ddonofrio/lwie/issues/53). A layout or method that wins only at some row counts is chosen by row count |

## Evidence

- [Protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md), [layouts](../../modules/apple-m5-pro/qwen4/compute/src/expert.rs) and their [test](../../modules/apple-m5-pro/qwen4/compute/tests/expert.rs)
- [Results](../../modules/apple-m5-pro/qwen4/expert-pass.md#results). With `tiles-walk-split4`, one dispatch for each expert takes 8.18 ms against 7.71 at 8 rows, 5.53 against 5.28 at 4 and the same at one and two

## History

- 2026-12-24 · Opened from issue #52, with the record written before the kernel.
- 2026-12-24 · The kernels match the scalar decoders on the M5 Pro over 16 real experts, for tiles of 1 to 8 rows.
- 2026-12-24 · Confirmed. The cost is 5% to 6% at 4 and 8 rows. Below that it is within 1%, so the prediction of at least 1% fails there.

## Next step

Use one dispatch for all experts of a block.
