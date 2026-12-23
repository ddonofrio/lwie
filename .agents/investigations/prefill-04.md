# PREFILL-04 · Choose the prompt attention kernel per block

**Status.** Unrecorded · **Stage.** Device test · **Scope.** Attention layers during blocked prefill · **Opened.** before 2026-12-20

## Reason

Reconstructed from code: a block holds many query rows over a growing key set, and reading the cache per query wastes shared work.

## Explanation

The policy reads individual queries for small inputs and computes block products when the last position of the block sees at least 64 keys. Other variants exist: a head-major layout, a register variant that needs Metal 4.1 and falls back to head-major, a device-query variant checked on two real 50K prompts, and paired attention with a single-attention control (`LWIE_TEST_SINGLE_PREFILL_ATTENTION`). All are checked for identical late-block bits.

## Evidence

- Code: [attention_dispatch.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_dispatch.rs), [prefill_attention_block.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_attention_block.metal), [prefill_attention_registers.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_attention_registers.metal), [prefill_attention_device_q.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_attention_device_q.metal)
- Checks: `block_attention_stays_within_the_fp16_route`, `head_major_prefill_matches_the_original_late_block_bits`, `register_prefill_preserves_late_block_bits_and_falls_back_to_head_major`, `paired_attn_preserves_live_state_and_logits` in [native_model.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs). Also [device_query_prefill_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/device_query_prefill_check.rs)
- **Missing, and closed as such.** The hypothesis record, the raw measurements, the builds compared and the decision. The numbers above come from code comments and were not rerun. The origin of the 64-key threshold and which variant is selected by default on the M5 Pro are unverified.

## History

- 2026-12-23 · Backfilled from code. Closed as Unrecorded by maintainer decision: the missing record stays missing and the technique stands as shipped.

## Next step

None is required. This entry is closed. A contributor who wants a measurement opens a new entry. A suggested starting point follows.

Trace the default dispatch at 10K with `LWIE_PREFILL_PROFILE=stages`, record which kernels run, and time each variant from the same state.
