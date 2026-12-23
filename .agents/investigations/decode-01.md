# DECODE-01 · Fuse per-token kernels to cut memory traffic

**Status.** Unrecorded · **Stage.** Device test · **Scope.** Single-token decode · **Opened.** before 2026-12-20

## Reason

Reconstructed from the [execution walkthrough](../../docs/architecture/qwen35-metal.md#decode-reduces-traffic-per-generated-token): each extra pass over an intermediate costs bandwidth on unified memory, so the decode step merges operations that share data.

## Explanation

Four fusions ship in the default build.

- Residual add and RMS normalization share one dispatch.
- Gate and up projections read each activation fragment once and write `SiLU(gate) × up`.
- The feed-forward down projection is stored in tiles, with Q8_0 values and scales split into planes at load.
- The two recurrent gate projections run together (`recurrent-gates-fused`).

The Cargo features `split-ffn`, `ffn-down-tile` and `recurrent-gates-fused` mark each as once optional. A plain step is quoted at 30.0 to 32.1 ms at short context in code comments. That figure is older than the 88 tokens/s of [STOCK-01](stock-01.md) and applies to an earlier state of the code.

## Evidence

- Code: [residual_rms.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/residual_rms.metal), [ffn_gate_up.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/ffn_gate_up.metal), [weights.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/weights.rs), [recurrent_dispatch.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/recurrent_dispatch.rs), [forward.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/forward.rs)
- Exactness check: `fused_plain_gate_projections_preserve_alpha_and_beta_bits` in [spec_q8_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_q8_check.rs)
- **Missing, and closed as such.** The hypothesis record, the raw measurements, the builds compared and the decision. The numbers above come from code comments and were not rerun. The saving of each fusion on its own is unknown.

## History

- 2026-12-23 · Backfilled from code. Closed as Unrecorded by maintainer decision: the missing record stays missing and the technique stands as shipped.

## Next step

None is required. This entry is closed. A contributor who wants a measurement opens a new entry. A suggested starting point follows.

A contributor who needs the size of one fusion builds the crate without its feature and runs a paired decode comparison. Issue #21 proposes extending the tiled layout to other projections. Record that under [SPLASH-01](splash-01.md) with a new ID.
