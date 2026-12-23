# VOCAB-01 · Skip vocabulary rows that cannot win and stay exact

**Status.** Unrecorded · **Stage.** Device test · **Scope.** Q8_0 output head, greedy selection and exact top-k for the sampler · **Opened.** before 2026-12-20

## Reason

Reconstructed from code: the output projection reads 248,320 rows per token, and the caller needs one winner or a few top candidates.

## Explanation

The head is split into high bits and a remainder at load. A first pass scores every row from the high plane with an error bound, seed rows give an exact cutoff, and only rows that can still win are scored with the original Q8_0 weights. Greedy selection stays on the GPU. For sampling, [select_top.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/select_top.metal) returns the exact top candidates.

The file header still calls the projection experimental, although the default features enable it through `sampling` and `speculative`. `sampling_measure_selection_cost` times arg-max selection against top-k selection with A/A rows. Comments in the MTP code price an exact vocabulary step at 3.2 ms and a high-plane read at about 215 MB per millisecond. The [PARITY-01](parity-01.md) probe confirmed that kept logits equal separately read scores bit for bit.

## Evidence

- Code: [vocab_prune.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/vocab_prune.rs), [vocab_prune.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/vocab_prune.metal), [native_sampling.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_sampling.rs)
- Checks: `sampling_top_candidates_equal_the_full_scores`, `sampling_measure_selection_cost` in [sampling_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/sampling_check.rs)
- **Missing, and closed as such.** The hypothesis record, the raw measurements, the builds compared and the decision. The numbers above come from code comments and were not rerun. No comparison against the unpruned projection is published.

## History

- 2026-12-23 · Backfilled from code. Closed as Unrecorded by maintainer decision: the missing record stays missing and the technique stands as shipped.

## Next step

None is required. This entry is closed. A contributor who wants a measurement opens a new entry. A suggested starting point follows.

Run a paired decode comparison with and without the `vocab-prune` feature. Issue #21 asks whether the technique still pays on Qwen4.
