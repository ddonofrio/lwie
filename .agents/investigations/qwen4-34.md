# QWEN4-34 · How fast can the rows of a pass attend over int8 keys and values?

**Status.** Confirmed, with a second form for several rows · **Stage.** Device test · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, ten attention blocks, 1 to 16 rows, up to 2,051 tokens · **Opened.** 2026-12-24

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
| Invariants | Stored codes equal the scalar reference's exactly. Outputs within 1e-5 of it, or within 5e-3 with BF16 queries. A row of a tree has the bits of the plain step for its path |
| Falsifier | More than 0.28 ms at one row, with the store included |
| Measurement | [The timing](../../modules/apple-m5-pro/qwen4/compute/examples/attention_time.rs): GPU time of one command with the ten blocks in a chain, after another command that reads 256 MB. Median of three for each visit, mirrored rounds |
| Decision | The form that wins at each number of rows and length of history is used there, if the difference passes five times the noise and all rounds agree |

## Evidence

- Code: [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/attention.metal) and [their Rust side](../../modules/apple-m5-pro/qwen4/compute/src/attention.rs)
- Tests: [on synthetic rows](../../modules/apple-m5-pro/qwen4/compute/tests/attention.rs) and [on the real model](../../modules/apple-m5-pro/qwen4/compute/examples/stage_check/checks/attention.rs)
- [The note](../../modules/apple-m5-pro/qwen4/attention.md) with the layout
- [Times and distances](../../modules/apple-m5-pro/qwen4/attention.md#times). Full output stays on the maintainer's Mac, in `~/lwie-attention-results`

## History

- 2026-12-24 · Opened. The kernel source ran in an emulation of the lanes on the CPU, with synthetic rows. All the stored codes, scales and index keys of 4,110 tokens equal the scalar ones, across two extents. Nine rows of a tree have the bits of their plain steps. The largest error of an output is 2.5e-6 of its root mean square, at 2,047 to 2,049 tokens. Nothing was timed.
- 2026-12-24 · First run on Metal, on the CI's virtual GPU. It allows this kernel 896 threads for each group and not 1,024, so no device test started. Without a given size, the attention now takes the largest group that the GPU runs. The timing fixes the size of every form.

- 2026-12-24 · First turn on the Mac mini. Every stored code of the ten blocks is right. The largest error of the output passed 1e-5 (7.6e-5 at 2,040 tokens), and each further row cost far more than in Splash. The absolute times were wrong, because they included the end of the read before each command.
- 2026-12-24 · Second turn, with a form in the matrix units and rows in f64. One row takes 0.25 ms at 1,000 tokens, under the 0.28 of the prediction. Two heads in a group do win at many rows, 1.56 ms against 2.62 at 16, but the matrix units take 0.35. They also win at one row from about 1,100 tokens.
- 2026-12-24 · The error was the reference's own. Over 2,040 tokens the kernel is two to five times closer to f64 than the f32 reference, without a lean to one side. A defect was looked for because the error grew with the text: safe math and the exact exponential give the same errors.
- 2026-12-25 · The sweep of eleven histories ran twice and moves the limits of `Form::new`. One row takes registers up to 950 tokens and not 1,024. Two, 3 and 4 rows take them up to 790, 340 and 300, not 512 and 128. Twelve rows take 4 parts and not 2. The gain at the lengths that change is 0.002 to 0.04 ms a pass. [The table](../../modules/apple-m5-pro/qwen4/attention.md#where-the-forms-cross) has the differences.

## Next step

None for the short form. [QWEN4-44](qwen4-44.md) covers the lengths past 2,051 tokens.
