# QWEN4-20 · Separate the codes of a routed expert from its scales

**Status.** Open · **Stage.** Prototype · **Scope.** Routed experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels · **Opened.** 2026-12-24

## Reason

[Issue #52](https://github.com/ddonofrio/lwie/issues/52), part of [#41](https://github.com/ddonofrio/lwie/issues/41). The file puts an 8 or 16-byte header before each 128 bytes of codes, so codes cross cache lines.

## Explanation

| Field | Record |
| --- | --- |
| Observation | LWIE's Q8_0 kernels gained from separate planes of values and scales, whose file blocks are 34 bytes long and unaligned |
| Mechanism | Codes start on 128-byte lines, so a line serves one block |
| Competing explanation | The headers of these formats are 8 and 16 bytes, so the codes are already aligned for 8-byte reads. The gain of Q8_0 came from its unaligned blocks |
| Prediction | Within 2% of the file's order |
| Control | The same kernels over the file's order ([QWEN4-18](qwen4-18.md)) |
| Inputs | Sixteen experts of the real file and eight input rows, copied over a store of thousands of slots. A step runs 40 blocks, each with experts of its own |
| Invariants | Each result stays within the limits of the protocol against the scalar decoders of #47. All layouts take the same bytes, so the store holds the same number of experts |
| Falsifier | More than 3% faster than the file's order at any row count, which would refute the competing explanation |
| Measurement | The [protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md): GPU time of one command of 40 blocks, mirrored orders, a repeated control, at 1, 2, 4 and 8 rows |
| Decision | The fastest layout that passes goes to [#54](https://github.com/ddonofrio/lwie/issues/54) and [#53](https://github.com/ddonofrio/lwie/issues/53). A layout or method that wins only at some row counts is chosen by row count |

## Evidence

- [Protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md), [layouts](../../modules/apple-m5-pro/qwen4/compute/src/expert.rs) and their [test](../../modules/apple-m5-pro/qwen4/compute/tests/expert.rs)
- **Missing.** Every time.

## History

- 2026-12-24 · Opened from issue #52, with the record written before the kernel.
- 2026-12-24 · The kernels match the scalar decoders on the M5 Pro over 16 real experts, for tiles of 1 to 8 rows.

## Next step

Compare with QWEN4-18 in the same run.
