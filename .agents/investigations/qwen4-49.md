# QWEN4-49 · Which experts are worth reading before a block of Qwen4 asks for them?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, one sequence, the speculation loop · **Opened.** 2026-12-24

## Reason

[Issue #107](https://github.com/ddonofrio/lwie/issues/107) asks whether an expert that is read ahead shortens a cycle. A block that misses an expert waits 0.6 ms or more for it on an idle device ([QWEN4-35](qwen4-35.md)).

## Explanation

| Field | Record |
| --- | --- |
| Observation | In a patched Splash with 6,614 slots, one guess per block shortened a cycle on code by 0.9 to 1.7 ms, and 14% of the guesses were right (PR #105). On prose the change was not resolved |
| Mechanism | A right guess ends its read, or a part of it, while the device computes earlier blocks. Competing explanation for no gain: the store of LWIE holds more experts and misses fewer, so few waits are left, and the reads of wrong guesses slow the needed ones |
| Prediction | Some rule avoids at least one missing expert in ten with the slots of the plan, and the cycle is then shorter on code |
| Limit of the gain | The time in which the device has no work in the cycles without read-ahead. The count gives the share of missing experts that a rule could serve if every read ended in time |
| Control | The same program and the same number of slots without rooms for guesses. A second control keeps the rooms and makes no guess, so the slots that the rooms cost are measured apart |
| Inputs | The four prompts of issue #42 (49, 38, 42 and 43 tokens), 1,024 tokens, launch sampling and temperature 0. Replies of 3,000 cycles after issue #92 |
| Invariants | A reply does not change with read-ahead. The replacement of the store does not know of guesses, so the missing experts of a repeated reply are the same in every arm |
| Falsifier | A rule avoids fewer than one missing expert in ten, or the cycle is not shorter in the paired runs |
| Measurement | Guesses read, right, late and refused for each cycle, bytes read ahead, missing experts, blocks that wait, time of a cycle, time without work on the device, and fetch time of the n-gram rows |
| Decision | On by default where a rule shortens the cycle and harms no other figure. If it wins on code only, the rule must tell the two apart from recent misses |

## Evidence

- [The note on read-ahead](../../modules/apple-m5-pro/qwen4/read-ahead.md)
- Code: [the rules and the count](../../modules/apple-m5-pro/qwen4/compute/src/expert_step/ahead.rs), [the rooms](../../modules/apple-m5-pro/qwen4/compute/src/expert_store/ahead.rs), [the reads](../../modules/apple-m5-pro/qwen4/compute/src/expert_store/files.rs)
- Tests: [rules, count and rooms](../../modules/apple-m5-pro/qwen4/compute/tests/expert_ahead.rs), [the expert step](../../modules/apple-m5-pro/qwen4/compute/tests/expert_step.rs) and [the whole engine](../../modules/apple-m5-pro/qwen4/compute/tests/verify.rs) with guesses
- **Missing.** Every run on a Mac, and every figure.

## Plan of the runs, fixed before the first

1. **Tests on the device.** `expert_step` and `verify`. Nothing is timed before both pass.
   Then the resident part of `expert_step_time` at 1, 4 and 8 rows gives what the routes take to write the guesses of the same block and of both blocks. The host reads nothing ahead there. If that is a visible part of what a rule gains, the next step is a kernel that reduces several rows at once, as the choice of the experts does.
2. **The count.** `speculate --guesses` records the scores and the missing experts of one reply for each prompt, at launch sampling, with 8,866 slots, with the 8,292 that the plan leaves at the full context, and with 6,614. No guess is read. `read_ahead` then counts every rule below over the same records:
   - `next-block` and `same-block`, each with one and with two guesses a block, and `agreed`
   - each of them with `likely`, which weighs a row by the chance that its token stays
   - thresholds on the weight, `least=0.05`, `0.1`, `0.2` and `0.4` for `next-block`, and `0.5`, `0.8` and `1.5` for `same-block`
   - thresholds on the recent misses, `misses=2`, `4` and `8`
   The record says how many experts a rule could serve. The slots that its rooms take add misses, about one slot for each room. The records with 8,866 and 8,292 slots give the misses that a lost slot adds, and the gain of a rule is counted after that loss.
3. **The choice.** A rule that avoids fewer than one missing expert in ten on every prompt, after the loss of its rooms, is not timed. Of the others, the rule of each source with the most right guesses for its bytes is timed, and the plain rule of that source beside it.
4. **The time**, each an ABBA comparison with a repeated arm for the noise:
   - without read-ahead against `next-block`
   - without read-ahead against `same-block`
   - the better one with two guesses a block
   - the better one with the threshold on misses that the count favors
   - the better one with 6,614 slots
   - the better one with guesses read in pieces of 1,024 KiB, as needed reads are, against 512 KiB (`GUESS_PIECE`)
   - no rooms against rooms without guesses, in processes that alternate
   Each arm also gives what guesses cost the needed reads: the mean time of a needed read, which is `read_time` over the experts in `bytes`, with and without guesses, and the share of used guesses that were late.
5. An arm wins when it is faster on the median of the four prompts and slower on none beyond the noise.

## History

- 2026-12-24 · Opened with the rules, the rooms, the priority of needed reads and the count, before any run on a Mac.
- 2026-12-24 · The kernels ran as C++ on a CPU, with a host that answers while they wait. A small model gives the same bits with five rules as without read-ahead, and misses the same experts. This says nothing about speed, nor about the memory order of the chip.

## Next step

Run the tests and the count on the Mac mini, after the speculation loop has its first rate.
