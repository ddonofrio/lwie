# ATTN-02 · Find where the matrix attention reader beats the chunked reader

**Status.** Unrecorded · **Stage.** Device test · **Scope.** Lanes of 1 to 8 query rows · **Opened.** before 2026-12-20

## Reason

Reconstructed from code: a pass with several query rows rereads the cache once per row in the chunked reader. A tensor-operation reader can read it once for all rows.

## Explanation

The matrix reader (`attention-matrix`, Metal TensorOps) costs 1.30e-4 ms per position for the first row and 0.05e-4 for each further row at 50,000 positions, against 1.310e-4 plus about 0.5e-4 per row for the split chunked reader. A code comment states the measured crossing: from 2,048 visible positions the matrix reader is faster for every lane width from 1 to 8.

The default policy is narrower than that finding. `MatrixReader::auto()` uses the matrix reader only for launches of two rows or more that see at least 2,048 positions. A single-row step keeps the chunked reader, which the comment calls as fast there, and this keeps plain generation bit for bit as it was.

## Evidence

- Code: [attention_dispatch.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_dispatch.rs), [attention_matrix.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_matrix.metal)
- Checks: `attention_matrix_dumps_and_step_times` in [attention_matrix_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_matrix_check.rs), [attention_matrix_metal.swift](../../modules/apple-m5-pro/qwen3.5/compute/tests/attention_matrix_metal.swift)
- **Missing, and closed as such.** The hypothesis record, the raw measurements, the builds compared and the decision. The numbers above come from code comments and were not rerun.

## History

- 2026-12-23 · Backfilled from code. Closed as Unrecorded by maintainer decision: the missing record stays missing and the technique stands as shipped.

## Next step

None is required. This entry is closed. A contributor who wants a measurement opens a new entry. A suggested starting point follows.

Rerun `attention_matrix_dumps_and_step_times` and publish the per-width table. This bears on [PARALLEL-01](parallel-01.md), where many lanes each launch one row.
