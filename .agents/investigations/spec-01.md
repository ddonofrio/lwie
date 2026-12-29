# SPEC-01 · Price a multi-position pass against a plain step

**Status.** Unrecorded · **Stage.** Device test · **Scope.** Passes of 2, 4, 8 and 16 positions over every Q8_0 projection · **Opened.** before 2026-12-20

## Reason

Reconstructed from code: verifying several known positions in one pass pays only if the pass costs much less than that many plain steps. A code study predicted the costs before the kernels existed.

## Explanation

One dispatch reads each weight once and computes N positions, bit for bit equal to the single-position kernel. Kernel shapes (rows per SIMD group, hold mode, SIMD groups, position groups) were swept in place and the fastest per layout and width is in the `SHAPES` table.

- Predicted at short context, in ms for widths 1, 2, 4, 8, 16: 30.0, 34.0, 34.5, 39.0, 58.5.
- Measured, as `PASS_COST` in plain steps including a rollback of about 0.95 ms, at 13 to 4,252 tokens of context: 1.09 for width 2, 1.13 for width 4 and 1.60 for width 8.

So four positions cost 13% more than one. This is the basis of [SPEC-02](spec-02.md) and [MTP-02](mtp-02.md).

## Evidence

- Code: [spec_q8.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_q8.rs), [spec_q8.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_q8.metal), [speculate.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/speculate.rs), predictions in [simulate.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/simulate.rs)
- Checks: `every_column_of_every_projection_matches_the_single_position_kernel_bit_for_bit`, `measure_multi_position_projections_in_place` in [spec_q8_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_q8_check.rs), with the sweep switches documented there
- **Missing, and closed as such.** The hypothesis record, the raw measurements, the builds compared and the decision. The numbers above come from code comments and were not rerun.

## History

- 2026-12-23 · Backfilled from code. Closed as Unrecorded by maintainer decision: the missing record stays missing and the technique stands as shipped.
- 2026-12-26 · [SPEC-03](spec-03.md) asks whether the matrix units make a pass of eight rows cheap.

## Next step

None is required. This entry is closed. A contributor who wants a measurement opens a new entry. A suggested starting point follows.

Rerun `measure_multi_position_projections_in_place` after any change to projection kernels or weight layout, and update `PASS_COST` from it.
