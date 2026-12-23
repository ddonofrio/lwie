# ATTN-01 · Choose the single-row attention reader

**Status.** Unrecorded · **Stage.** Device test · **Scope.** Decode attention for one query row · **Opened.** before 2026-12-20

## Reason

Reconstructed from code: the per-token attention read grows with context, and several kernels compete for it.

## Explanation

Four readers exist. The legacy reader, the shared K/V reader that stages one K/V head for four query heads (`kv-shared`), and the chunked reader in serial and split forms. The default is the chunked reader with split kernels. `chunked_reader` selects `auto`, `serial` or `split` per session.

Constants fitted at 50,000 positions give the split reader 1.310e-4 ms per position per pass for one row and the serial reader 2.02e-4 ms. Measured per layer, the split kernels took 0.819, 1.07, 1.82 and 3.11 ms for 1, 2, 4 and 8 rows. `measure_chunked_against_legacy_attention` compares readers from one restored state with A/A pairs.

## Evidence

- Code: [attention_dispatch.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_dispatch.rs), [attention_chunked.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_chunked.metal), [attention_shared.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_shared.metal), lane cost tables in [speculate.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/speculate.rs)
- Checks: `measure_chunked_against_legacy_attention` in [native_model.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs), [attention_chunked_metal.swift](../../modules/apple-m5-pro/qwen3.5/compute/tests/attention_chunked_metal.swift)
- [Module controls](../../modules/apple-m5-pro/qwen3.5/plugin/README.md#model-local-tuning), [note](../notes/2026-12-20-reader-controls.md)
- **Missing, and closed as such.** The hypothesis record, the raw measurements, the builds compared and the decision. The numbers above come from code comments and were not rerun.

## History

- 2026-12-23 · Backfilled from code. Closed as Unrecorded by maintainer decision: the missing record stays missing and the technique stands as shipped.

## Next step

None is required. This entry is closed. A contributor who wants a measurement opens a new entry. A suggested starting point follows.

Rerun `measure_chunked_against_legacy_attention` at 3,000 and 50,000 positions and publish the paired table.
