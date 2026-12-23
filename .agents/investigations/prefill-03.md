# PREFILL-03 · Use FP16 operands and fused stores in prefill

**Status.** Unrecorded · **Stage.** Device test · **Scope.** Default prompt path · **Opened.** before 2026-12-20

## Reason

Reconstructed from the [execution walkthrough](../../docs/architecture/qwen35-metal.md#prefill-distributes-work-across-known-positions): operand traffic dominates block projections, and half-precision operands with an FP32 accumulator halve it.

## Explanation

The FP16 kernels stage quantized weights for a block as half-precision operands and accumulate in FP32. Some intermediate stores are FP16. This rounds intermediates, so exactness holds only inside the FP16 route. The checks require identical first IDs on fixtures and bit-identical results across block widths.

Further steps with their control switches:

- Activation fused into the half store (`LWIE_TEST_UNFUSED_HALF_ACTIVATE`), and direct half activation.
- Feed-forward RMS written directly as half input for full blocks (`LWIE_TEST_HALF_FFN_RMS`).
- Fused up projection that reuses the full-block input, with a scalar fallback on a layout mismatch (`LWIE_TEST_UP_LAYOUT_MISMATCH`).
- Interleaved pack of the GPU scratch for tiles of 64 rows and at least 384 positions, against a row-major pack (`LWIE_TEST_ROW_MAJOR_PACK`). The CPU keeps the original layout.

A test name says FP16 prefill was opt-in when written. The plugin now defaults to it. [PARITY-01](parity-01.md) lists FP16 rounding as an untested suspect.

## Evidence

- Code: [prefill_half.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_half.metal), [native_hybrid.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs), [native_encoder.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_encoder.rs)
- Checks in native_model.rs: `prefill_fp16_is_opt_in_and_preserves_fixture_first_ids`, `wide_blocks_leave_the_fp16_route_bit_identical`, `direct_half_activation_preserves_prefill_state_and_first_logits`, `fused_up_reuses_full_block_input_without_changing_prefill`, `fused_ffn_rms_writes_exact_half_input_for_full_blocks`
- **Missing, and closed as such.** The hypothesis record, the raw measurements, the builds compared and the decision. The numbers above come from code comments and were not rerun. The tolerance accepted when FP16 became the default is unrecorded.

## History

- 2026-12-23 · Backfilled from code. Closed as Unrecorded by maintainer decision: the missing record stays missing and the technique stands as shipped.

## Next step

None is required. This entry is closed. A contributor who wants a measurement opens a new entry. A suggested starting point follows.

Publish an FP32 against FP16 prefill comparison: time to first token and token parity on the reference prompts. Issue #21 proposes unpacking in registers instead of a staged buffer. Record that under [SPLASH-01](splash-01.md).
