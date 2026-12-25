# QWEN4-19 · Interleave 32 rows of a routed expert

**Status.** Confirmed · **Stage.** Device test · **Scope.** Routed experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels · **Opened.** 2026-12-24

## Reason

[Issue #52](https://github.com/ddonofrio/lwie/issues/52), part of [#41](https://github.com/ddonofrio/lwie/issues/41). The lanes of a SIMD group each compute one output, so the file's order sends them to 32 places 1,088 bytes apart.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash stores its experts with 64 rows side by side |
| Mechanism | With 32 rows side by side, one step of a SIMD group reads 1,024 consecutive bytes of codes. Fewer cache lines are open at once |
| Competing explanation | The 32 streams of the file's order are each sequential. The cache and the prefetch hide the difference |
| Prediction | At most 5% faster than the file's order in the kernels where a lane owns an output, and slower in the kernel where a SIMD group owns one |
| Control | The same kernels over the file's order ([QWEN4-18](qwen4-18.md)) |
| Inputs | Sixteen experts of the real file and eight input rows, copied over a store of thousands of slots. A step runs 40 blocks, each with experts of its own |
| Invariants | Each result stays within the limits of the protocol against the scalar decoders of #47. All layouts take the same bytes, so the store holds the same number of experts |
| Falsifier | No row count is faster than the file's order by more than the noise |
| Measurement | The [protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md): GPU time of one command of 40 blocks, mirrored orders, a repeated control, at 1, 2, 4 and 8 rows |
| Decision | The fastest layout that passes goes to [#54](https://github.com/ddonofrio/lwie/issues/54) and [#53](https://github.com/ddonofrio/lwie/issues/53). A layout or method that wins only at some row counts is chosen by row count |

## Evidence

- [Protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md), [layouts](../../modules/apple-m5-pro/qwen4/compute/src/expert.rs) and their [test](../../modules/apple-m5-pro/qwen4/compute/tests/expert.rs)
- [Results](../../modules/apple-m5-pro/qwen4/expert-pass.md#results). With `walk` and four pieces, `columns` takes 8.21 ms against 8.73 at 8 rows and 2.50 against 2.74 when two rows share 8 experts

## History

- 2026-12-24 · Opened from issue #52, with the record written before the kernel.
- 2026-12-24 · The kernels match the scalar decoders on the M5 Pro over 16 real experts, for tiles of 1 to 8 rows.
- 2026-12-24 · Confirmed. Interleaving is faster where a lane owns an output, by 4% to 9%, more than the 5% predicted at some row counts. Where a SIMD group owns one it is slower in mixed steps, as predicted.

## Next step

`tiles` uses this order for gate and up. See [QWEN4-22](qwen4-22.md) for down.
