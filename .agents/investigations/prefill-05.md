# PREFILL-05 · Remove repeated recurrent work in prefill

**Status.** Unrecorded · **Stage.** Device test · **Scope.** Recurrent layers during blocked prefill · **Opened.** before 2026-12-20

## Reason

Reconstructed from code: the first recurrent layer's projections depend only on the token ID, so repeated tokens in a prompt repeat the same work. The delta state update is sequential per position.

## Explanation

Two lines of work:

- **First-layer dictionary.** Unique token IDs are projected once and scattered to their positions (`dictionary_inputs`, `dictionary_scatter`). `LWIE_TEST_DICTIONARY_BASELINE` disables it and `LWIE_TEST_DICTIONARY_PROFILE` profiles it. The same idea drives the first projection cache of [PAIR-01](pair-01.md) during generation.
- **Multi-row delta kernels.** Delta steps over two and four rows for widths of at least 256, with a single-row control (`LWIE_TEST_SINGLE_DELTA_ROW`), and prepared recurrent inputs whose owner can be the device.

All are checked for exact state against the plain route.

## Evidence

- Code: [native_hybrid.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs), [prefill_recurrent_inputs_owned.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_recurrent_inputs_owned.metal), [delta_step.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/delta_step.metal)
- Checks: `first_recurrent_dictionary_records_first_and_second_requests`, `first_recurrent_dictionary_preserves_real_prefill_state`, `delta_two_preserves_live_state_and_logits` in [native_model.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs). Also [prefill_delta_four_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_delta_four_check.rs) and [prefill_recurrent_inputs_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_recurrent_inputs_check.rs)
- **Missing, and closed as such.** The hypothesis record, the raw measurements, the builds compared and the decision. The numbers above come from code comments and were not rerun.

## History

- 2026-12-23 · Backfilled from code. Closed as Unrecorded by maintainer decision: the missing record stays missing and the technique stands as shipped.

## Next step

None is required. This entry is closed. A contributor who wants a measurement opens a new entry. A suggested starting point follows.

Run `first_recurrent_dictionary_records_first_and_second_requests` with and without `LWIE_TEST_DICTIONARY_BASELINE` on a 10K code prompt and record the saving.
