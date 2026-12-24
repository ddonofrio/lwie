# QWEN4-34 · How fast can the rows of a pass attend over int8 keys and values?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, ten attention blocks, 1 to 16 rows, up to 2,051 tokens · **Opened.** 2026-12-24

## Reason

[Issue #82](https://github.com/ddonofrio/lwie/issues/82) builds the attention of the first Qwen4 version from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54).

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash's attention dispatches take 0.28 ms in a plain step and 0.31 ms at 8 rows, each dispatch alone ([PR #72](https://github.com/ddonofrio/lwie/pull/72)). It runs three for each block: one that stores, one that attends over a split of the history, and one that joins the splits |
| Mechanism | One group computes one query head over the whole history, so nothing is left to join and a block needs two dispatches. Every group reads the history again. Competing explanation: those repeated reads and the int8 to f32 conversions cost more than the join saves, first at many rows |
| Prediction | The ten blocks take less than 0.28 ms at one row. At 8 and 16 rows the form with two heads in a group wins, because it reads and converts half as often |
| Limit of the gain | 0.28 ms of a plain step of 15.4 ms. The dispatch and the wait that disappear in each block come on top, and only the chain of a whole step shows them |
| Control | The first form, run twice in every round. Splash's figures are an outside reference and not a paired control |
| Inputs | A synthetic history of 100, 1,000 and 2,000 tokens. The time does not depend on the values |
| Invariants | Stored codes equal the scalar reference's exactly. Outputs within 1e-5 of it. A row of a tree has the bits of the plain step for its path |
| Falsifier | More than 0.28 ms at one row, with the store included |
| Measurement | [The timing](../../modules/apple-m5-pro/qwen4/compute/examples/attention_time.rs): GPU time of one command with the ten blocks in a chain, after another command that reads 256 MB. Median of three for each visit, mirrored rounds |
| Decision | The form that wins at each number of rows and length of history is used there, if the difference passes five times the noise and all rounds agree |

## Evidence

- Code: [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/attention.metal) and [their Rust side](../../modules/apple-m5-pro/qwen4/compute/src/attention.rs)
- Tests: [on synthetic rows](../../modules/apple-m5-pro/qwen4/compute/tests/attention.rs) and [on the real model](../../modules/apple-m5-pro/qwen4/compute/examples/stage_check/checks/attention.rs)
- [The note](../../modules/apple-m5-pro/qwen4/attention.md) with the layout
- **Missing.** The check on the real model and every time.

## History

- 2026-12-24 · Opened. The kernel source ran in an emulation of the lanes on the CPU, with synthetic rows. All the stored codes, scales and index keys of 4,110 tokens equal the scalar ones, across two extents. Nine rows of a tree have the bits of their plain steps. The largest error of an output is 2.5e-6 of its root mean square, at 2,047 to 2,049 tokens. Nothing was timed.
- 2026-12-24 · First run on Metal, on the CI's virtual GPU. It allows this kernel 896 threads for each group and not 1,024, so no device test started. Without a given size, the attention now takes the largest group that the GPU runs. The timing fixes the size of every form.

## Next step

Run the stage check and the timing on the Mac mini. If many rows are slow, try the matrix units with BF16 queries, which the design allows within 5e-3.
