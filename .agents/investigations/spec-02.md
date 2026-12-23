# SPEC-02 · Speed up generation with a suffix-lookup proposer

**Status.** Unrecorded · **Stage.** Device test · **Scope.** Greedy and sampled generation in the compute library · **Opened.** before 2026-12-20

## Reason

Reconstructed from code: code and repetitive text repeat earlier token runs, so a proposer that needs no model can guess the next tokens and a wide pass can verify them at the cost found in [SPEC-01](spec-01.md).

## Explanation

The proposer indexes the observed IDs by suffix hash and proposes the continuation of the latest match. The engine carries the number of proposals that maximizes expected tokens per unit of pass cost given an acceptance estimate, and takes a plain step otherwise. Rejected positions roll back. An offline simulator replays greedy dumps to compute acceptance without the GPU.

The path is exact by construction, and the checks compare tokens, logits and state with plain steps. It runs only inside the compute library and the benchmark adapters. The plugin's ordinary generation does not use it. The benchmark of [MTP-01](mtp-01.md) ran with lookup disabled.

## Evidence

- Code: [propose.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/propose.rs), [speculate.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/speculate.rs), [simulate.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/simulate.rs), [agreement.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/agreement.rs)
- Checks: `speculative_measure_against_plain_on_the_dumps` in [speculate_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/speculate_check.rs), `sampling_speculative_equals_plain_and_measure` in [sampling_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/sampling_check.rs)
- **Missing, and closed as such.** The hypothesis record, the raw measurements, the builds compared and the decision. The numbers above come from code comments and were not rerun. No acceptance rates or speedups are published, and the dump fixtures named by `LWIE_TEST_DUMPS` are outside the repository.

## History

- 2026-12-23 · Backfilled from code. Closed as Unrecorded by maintainer decision: the missing record stays missing and the technique stands as shipped.

## Next step

None is required. This entry is closed. A contributor who wants a measurement opens a new entry. A suggested starting point follows.

Run the offline simulator on the published benchmark outputs to get acceptance per workload without the GPU. Then decide whether to expose the lookup proposer in the plugin, and record that decision.
