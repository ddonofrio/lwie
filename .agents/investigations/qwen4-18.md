# QWEN4-18 · Run a routed expert from the file's own bytes

**Status.** Rejected · **Stage.** Device test · **Scope.** Routed experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels · **Opened.** 2026-12-24

## Reason

[Issue #52](https://github.com/ddonofrio/lwie/issues/52), part of [#41](https://github.com/ddonofrio/lwie/issues/41). Splash rearranges every expert that it reads from the SSD before it can use it.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash's expert passes take about 11.9 ms of a cycle at 8 rows and 4.3 ms at one, against 6.4 and 1.8 ms to read their bytes ([QWEN4-12](https://github.com/ddonofrio/lwie/pull/72)). Its repack of the experts just read takes 2.9 ms more with each dispatch alone |
| Mechanism | In both formats 64 consecutive inputs of a row are 32 consecutive bytes of codes, so a lane can decode them in place. Three changes against Splash's kernels should save time: the scale multiplies a sum of 32 products and not each weight, gate and up share each read of the input, and at one or two rows a lane keeps its inputs in registers while it goes through the output rows |
| Competing explanation | The time goes to starting and draining many short dispatches, which no layout changes. A run without the dependencies between dispatches tells the two apart |
| Prediction | At 8 rows on 28 experts, 40 blocks take at most 9.0 ms. At one row on 8 experts they take at most 3.2 ms. Reading in place costs at most 3% over the best rearranged layout |
| Control | Splash's own layer benchmark at `4250b866` in the same formats, and the `columns` layout of [QWEN4-19](qwen4-19.md) |
| Inputs | Sixteen experts of the real file and eight input rows, copied over a store of thousands of slots. A step runs 40 blocks, each with experts of its own |
| Invariants | Each result stays within the limits of the protocol against the scalar decoders of #47. All layouts take the same bytes, so the store holds the same number of experts |
| Falsifier | A rearranged layout is more than 3% faster at 8 rows, and the gain covers its conversion of the experts that miss |
| Measurement | The [protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md): GPU time of one command of 40 blocks, mirrored orders, a repeated control, at 1, 2, 4 and 8 rows |
| Decision | The fastest layout that passes goes to [#54](https://github.com/ddonofrio/lwie/issues/54) and [#53](https://github.com/ddonofrio/lwie/issues/53). A layout or method that wins only at some row counts is chosen by row count |

## Evidence

- [Protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md), [layouts](../../modules/apple-m5-pro/qwen4/compute/src/expert.rs) and their [test](../../modules/apple-m5-pro/qwen4/compute/tests/expert.rs)
- [Results](../../modules/apple-m5-pro/qwen4/expert-pass.md#results). The best kernel over the file takes 2.23 ms at one row, 8.50 at 8 rows on 28 experts

## History

- 2026-12-24 · Opened from issue #52, with the record written before the kernel.
- 2026-12-24 · The kernels match the scalar decoders on the M5 Pro over 16 real experts, for tiles of 1 to 8 rows.
- 2026-12-24 · Rejected. The two times are below their predictions of 3.2 and 9.0 ms, but the file's order costs 9% to 11% over `tiles` at 8 rows, not at most 3%. That gain of 0.7 to 0.8 ms exceeds the 0.34 ms of converting 26 experts. At one row the file's order stays 2% ahead of `tiles`.

## Next step

Reopen if conversions beside SSD reads cost more than 0.7 ms in a step. Then `nibbles`, which converts inside the slot, comes first.
