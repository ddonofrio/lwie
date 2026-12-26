# QWEN4-22 · Let the matrix units read the down matrix as 4-bit codes

**Status.** Confirmed · **Stage.** Device test · **Scope.** Routed experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels · **Opened.** 2026-12-24

## Reason

[Issue #52](https://github.com/ddonofrio/lwie/issues/52), part of [#41](https://github.com/ddonofrio/lwie/issues/41). The device showed that `matmul2d` multiplies BF16 rows by unsigned 4-bit weights straight from memory, and all sums of small integers were exact.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Every kernel of QWEN4-18 to 20, and Splash's, decodes each code into FP16 with shader instructions. The down matrix is 35% of an expert's bytes, and its Q4_K codes are plain 4-bit integers |
| Mechanism | With the 32 codes of a group side by side in 16 bytes, the matrix units load and convert them. The lanes only scale the sum of each group, with scales that each lane decodes once for its own column |
| Competing explanation | The down pass waits for memory or for the start of its threadgroups, so free decoding saves nothing. A product padded to 8 or 16 rows can also cost more than registers at one row |
| Prediction | At 8 rows on 28 experts, the whole pass takes at least 5% less than the best kernel without it. At one row the sign is open |
| Control | The same kernels over the file's order ([QWEN4-18](qwen4-18.md)) |
| Inputs | Sixteen experts of the real file and eight input rows, copied over a store of thousands of slots. A step runs 40 blocks, each with experts of its own |
| Invariants | Each result stays within the limits of the protocol against the scalar decoders of #47. All layouts take the same bytes, so the store holds the same number of experts |
| Falsifier | No row count gains more than the noise, or the gain is below the cost of rearranging the down codes of the experts that miss |
| Measurement | The [protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md): GPU time of one command of 40 blocks, mirrored orders, a repeated control, at 1, 2, 4 and 8 rows |
| Decision | The fastest layout that passes goes to [#54](https://github.com/ddonofrio/lwie/issues/54) and [#53](https://github.com/ddonofrio/lwie/issues/53). A layout or method that wins only at some row counts is chosen by row count |

## Evidence

- [Protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md), [layouts](../../modules/apple-m5-pro/qwen4/compute/src/expert.rs) and their [test](../../modules/apple-m5-pro/qwen4/compute/tests/expert.rs)
- [Results](../../modules/apple-m5-pro/qwen4/expert-pass.md#results). `nibbles-split4` takes 8.00 ms against 8.50 for `file-split4` at 8 rows, and `tiles-walk-split4` 7.78 against 8.21 for `columns-walk-split4`

## History

- 2026-12-24 · Opened from issue #52, after the device accepted 4-bit weights from memory, with the record written before the kernel. The gate and up codes of IQ4_XS index a table of uneven values, so they cannot take this path.
- 2026-12-24 · Confirmed. The gain is 5% to 6% at 8 rows. At one row the matrix units lose about 2%. The first form of the layout kept all headers after all codes. Now each 32 rows keep theirs, so the conversion needs no other buffer.

## Next step

A step of one row can compute down with `rows` over the same layout, the kernels `from2`.
