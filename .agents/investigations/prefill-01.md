# PREFILL-01 · Process the prompt in layer-major blocks

**Status.** Unrecorded · **Stage.** Device test · **Scope.** Prompt blocks of 1,024, 2,048 and 4,096 positions · **Opened.** before 2026-12-20

## Reason

Reconstructed from the [execution walkthrough](../../docs/architecture/qwen35-metal.md#prefill-distributes-work-across-known-positions): all prompt positions are known at once, so one weight row can serve many positions.

## Explanation

Blocked prefill processes a block layer by layer. Automatic selection prefers 1,024 positions and 2,048 for FP16 prompts longer than 2,048. Doubling the width halves staging operations per position and budgets another 144 MiB of workspace. The final partial block and the last position have their own schedules. `prefill_width` fixes the width at load.

Code comments still call the layer-major path experimental, though the module default uses it with FP16 operands ([PREFILL-03](prefill-03.md)). Variants with switches: a compact against a disjoint workspace (`LWIE_TEST_DISJOINT_PREFILL`), a legacy tail (`LWIE_TEST_LEGACY_PREFILL_TAIL`) and a padded tail. The published prefill rates are in [STOCK-01](stock-01.md).

## Evidence

- Code: [prefill.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs), [prefill.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.metal), [native_hybrid.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs), width selection in [native_model.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs)
- Checks in native_model.rs: `blocked_prefill_preserves_greedy_tokens_at_boundaries_and_continuation`, `wide_blocks_leave_the_fp16_route_bit_identical`, `compact_prefill_reuses_workspace_without_changing_live_state`, `padded_tail_preserves_live_state`
- Profiling: `LWIE_PREFILL_PROFILE=coarse|stages`, which turns the prepared recurrent-input route off
- **Missing, and closed as such.** The hypothesis record, the raw measurements, the builds compared and the decision. The numbers above come from code comments and were not rerun. No comparison of widths or of blocked against serial prefill is published.

## History

- 2026-12-23 · Backfilled from code. Closed as Unrecorded by maintainer decision: the missing record stays missing and the technique stands as shipped.

## Next step

None is required. This entry is closed. A contributor who wants a measurement opens a new entry. A suggested starting point follows.

Measure time to first token at 10K and 100K for widths 1,024, 2,048 and 4,096 with the SDK option, in mirrored order.
