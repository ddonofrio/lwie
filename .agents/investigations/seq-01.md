# SEQ-01 · Advance two sequences together

**Status.** Unrecorded · **Stage.** Device test · **Scope.** Native sessions with two lanes sharing one set of weights · **Opened.** before 2026-12-20

## Reason

Reconstructed from code: two requests that share weights can share each weight read if their rows go through one pass.

## Explanation

`NativeModel::load_sequences` keeps separate K/V and recurrent state per lane. A joint step puts one row per lane through the multi-position kernels of [SPEC-01](spec-01.md). `sequences_measure_two_in_parallel_against_one_after_the_other` times parallel against serial generation in mirrored order with A/A noise for each mode. `measure_paired_decode_noise` is the A/A instrument check. `LWIE_SPEC_RECURRENCE=deferred` selects a deferred grouped recurrence whose equality with forced keeps is tested.

The only published numbers are those of [PARALLEL-01](parallel-01.md): at 50K, two lanes gave 78.046 tokens/s in aggregate against 79.562 for one.

## Evidence

- Code: [sequences.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/sequences.rs), [pair_readiness.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/pair_readiness.rs)
- Checks: [sequences_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/sequences_check.rs), [sequences_speculate_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/sequences_speculate_check.rs)
- **Missing, and closed as such.** The hypothesis record, the raw measurements, the builds compared and the decision. The numbers above come from code comments and were not rerun.

## History

- 2026-12-23 · Backfilled from code. Closed as Unrecorded by maintainer decision: the missing record stays missing and the technique stands as shipped.

## Next step

None is required. This entry is closed. A contributor who wants a measurement opens a new entry. A suggested starting point follows.

Rerun the two-lane measurement at 10K and 50K and compare it with `PASS_COST` for width 2. A joint step that costs more than 1.09 plain steps points at per-lane work outside the shared projections.
