# PREFILL-02 · Split FP32 projections between CPU and GPU

**Status.** Unrecorded · **Stage.** Prototype · **Scope.** Opt-in hybrid prefill on Apple M5 Pro · **Opened.** before 2026-12-20

## Reason

Reconstructed from code and the research guide's remark that an idle CPU can prepare work while the GPU reads: during prefill the CPU could compute a share of each projection with BLAS.

## Explanation

`set_hybrid_prefill` enables concurrent CPU and GPU FP32 projections and refuses any device other than an M5 Pro. A comment calls the path experimental and requires an explicit request. Another notes that at the tested width CPU expansion and extra joins amortize only for the feed-forward projections. `LWIE_TEST_SERIAL_HYBRID_BLAS` is a control that removes the parallel BLAS.

The default prompt path is FP16 ([PREFILL-03](prefill-03.md)), which skips the host workspace. The hybrid path therefore appears to have lost to FP16, but no record states that.

## Evidence

- Code: [native_hybrid.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs), `set_hybrid_prefill` in [native_model.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs)
- Checks in native_model.rs: `hybrid_preserves_live_state_and_logits`, `parallel_cblas_matches_live_state_and_logits`, `interleave_preserves_live_state_and_logits`, `unprepared_half_restores_host_workspace_when_switching_to_fp32`
- **Missing, and closed as such.** The hypothesis record, the raw measurements, the builds compared and the decision. The numbers above come from code comments and were not rerun.

## History

- 2026-12-23 · Backfilled from code. Closed as Unrecorded by maintainer decision: the missing record stays missing and the technique stands as shipped.

## Next step

None is required. This entry is closed. A contributor who wants a measurement opens a new entry. A suggested starting point follows.

Compare hybrid FP32 with FP16 prefill once at 10K and record the result. If FP16 wins at every width, record the hybrid path as Rejected in the new entry and consider removing it.
