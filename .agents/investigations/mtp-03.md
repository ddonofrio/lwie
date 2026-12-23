# MTP-03 · Keep paired MTP state exact at terminal outputs

**Status.** Unrecorded · **Stage.** Device test · **Scope.** Two lanes with the prediction head, greedy and sampled · **Opened.** before 2026-12-20

## Reason

Reconstructed from tests named after the notes D02, D49 and D52: a paired run that ends at an output limit or stop token had to leave each lane's trunk state exact and resumable. A D49 trace is quoted in which lane B held anchor 285 and the lookup wanted 641, 6066 and 313.

## Explanation

These are correctness investigations with no timing. The tests require that a terminal result consumes no more than its last visible anchor, that K/V and recurrent bytes equal a direct replay, that the next plain step returns the plain run's ID, and that draft tails keep lanes independent after unequal verdicts. `LWIE_D52_PREPARED` repeats D52 with the prepared vocabulary scorer of [MTP-02](mtp-02.md).

## Evidence

- Checks: [d52_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/d52_check.rs), [mtp_paired_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_paired_check.rs), [paired_anchor_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/paired_anchor_check.rs), [paired_catch_up_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/paired_catch_up_check.rs)
- **Missing.** The defect reports D02, D49 and D52 themselves, and the date and result of the last device run of these tests.

## History

- 2026-12-23 · Backfilled from code. Outcome unrecorded.

## Next step

Run the four check files on the M5 Pro with the head and record the result here. They need the prompt fixtures named by `LWIE_TEST_SUITE50K_PROMPTS`, which are outside the repository.
