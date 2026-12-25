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
| Inputs | The four prompts of issue #42 (49, 38, 42 and 43 tokens), the first 256 tokens of a reply, launch sampling |
| Invariants | A reply does not change with read-ahead. The replacement of the store does not know of guesses, so the missing experts of a repeated reply are the same in every arm |
| Falsifier | The first 256 tokens do not take less time in the paired runs |
| Measurement | Guesses read, right, late and refused for each cycle, bytes read ahead, missing experts, blocks that wait, time of a cycle, time without work on the device, and fetch time of the n-gram rows |
| Decision | On by default where a rule shortens the cycle and harms no other figure. If it wins on code only, the rule must tell the two apart from recent misses |

## Evidence

- [The note on read-ahead](../../modules/apple-m5-pro/qwen4/read-ahead.md)
- Code: [the rules and the count](../../modules/apple-m5-pro/qwen4/compute/src/expert_step/ahead.rs), [the rooms](../../modules/apple-m5-pro/qwen4/compute/src/expert_store/ahead.rs), [the reads](../../modules/apple-m5-pro/qwen4/compute/src/expert_store/files.rs)
- Tests: [rules, count and rooms](../../modules/apple-m5-pro/qwen4/compute/tests/expert_ahead.rs), [the expert step](../../modules/apple-m5-pro/qwen4/compute/tests/expert_step.rs) and [the whole engine](../../modules/apple-m5-pro/qwen4/compute/tests/verify.rs) with guesses
- **Missing.** Every run on a Mac, and every figure.

## What the recorded routes say

Two counts moved this question to the start of a reply. Neither is a time.

- **Steady replies leave little to win.** With 8,866 slots and contexts below 2,051 tokens, the cycle waits 0.22 to 0.60 ms for experts ([issue #128](https://github.com/ddonofrio/lwie/issues/128), measured on the Mac).
- **The start of a reply misses more.** The thread of [issue #49](https://github.com/ddonofrio/lwie/issues/49) counted guesses of the next block's router on eight recorded replies. The passes have 4 rows, each block makes one guess, and every right guess counts as in time. The [answer on the issue](https://github.com/ddonofrio/lwie/issues/107#issuecomment-8049006119) says what the count leaves out.

| Store | Missing for each pass | Avoided | Wrong reads for each right one |
| --- | ---: | ---: | ---: |
| First 256 tokens, fresh process, first fill alike for every block | 10.1 | 33% | 4 |
| First 256 tokens, after a reply of another kind | 6.1 | 34% | 5 |
| First 256 tokens, fresh process, filled by saved uses | 2.2 | 32% | 15 |
| Whole replies with 8,292 slots | 2.3 to 3.1 | 27% | 13 to 18 |

`next-block:misses=4` lies between the first two rows and the others. At 0.3 ms for each right guess, which is Splash's figure and not one of LWIE, it saves at most 65 ms and 40 ms of the first 256 tokens. That is 2% to 3% of their time.

The runs of [issue #131](https://github.com/ddonofrio/lwie/issues/131) then measured the misses on the Mac, in fresh processes and after the first token of replies of 256 tokens:

| Prompt | Experts read without a file of uses | With it |
| --- | ---: | ---: |
| code | 888 | 179 to 183 |
| code-new | 1,089 | 169 to 236 |
| prose | 552 | 77 to 99 |
| prose-new | 715 to 754 | 209 to 227 |

- **Without the file** a cycle misses 5 to 11 experts, so the rule would be on. A third of them at 0.3 ms each is at most 2% to 5% of the time of the reply.
- **With the file**, the default for normal use, a cycle misses 0.8 to 2.5. The threshold keeps the rule off, and a rule without one can save at most about 1%.
- The replies with the file were 0.13 to 0.25 s shorter for 464 to 890 fewer reads, which is 0.26 to 0.42 ms for each. Their texts differ, so this only agrees with the 0.3 ms and does not replace it.
- What a store filled by the file misses after a reply of another kind is not measured. That is also normal use.

## Plan of the runs, fixed before the first

One turn of about 35 minutes. The runs of issue #131 pass the condition set for it, 4 missing experts or more for each pass at a start without the file of uses. They also made the file the default, so the turn has both cases.

1. **Tests on the device.** `expert_step` and `verify`. Nothing is timed before both pass.
2. **The time at the start of a reply.** `speculate`, one process for each run. Each process generates 256 tokens for one prompt and then 256 for a prompt of the other kind, under the same arm. The pairs are code with prose and code-new with prose-new, in both orders, so each of the four prompts is once the start of a process and once the start after another kind.
   - With a copy of the file of uses from issue #131, which no run changes: `1x4r` without rooms, `1x4r+next-block` and `1x4r+next-block:misses=4` with 8 rooms.
   - Without the file: `1x4r` without rooms, and `1x4r+next-block:misses=4` with 8 rooms.
   - The arms of a round share a seed, and `r` keeps the rows of the passes from following the clock. Texts that differ inside a round stop the comparison.
   - Rounds alternate the order of the arms, forward and backward. There are as many whole pairs of rounds as the turn allows, and at least two pairs.
   - `next-block:misses=4:most=2` with 16 rooms joins only if time is left.
3. **The figures.** The time of the 256 tokens after the first one, paired within a round, for the start of a process and for the start after another kind apart, with and without the file. Beside it: missing experts, guesses read, used and late, and bytes read ahead.
4. **The decision.** An arm wins a case if the 95% interval of the paired difference lies below zero over the four prompts, and no prompt is slower with its own interval above zero. The rule that wins goes on by default where it wins. A last run of 1,024 tokens on each prompt against the control has to show no loss there. If no arm wins, the proposal is to close the issue.

Guesses of the same block, `agreed`, `likely` and thresholds on the weight are not in this turn. No recording holds the scores that a count of `same-block` needs, so one process for each prompt also runs `1x4r` with `--guesses` after the timing, and `read_ahead` counts those rules later without the Mac.

## History

- 2026-12-24 · Opened with the rules, the rooms, the priority of needed reads and the count, before any run on a Mac.
- 2026-12-24 · The kernels ran as C++ on a CPU, with a host that answers while they wait. A small model gives the same bits with five rules as without read-ahead, and misses the same experts. This says nothing about speed, nor about the memory order of the chip.
- 2026-12-24 · The first plan had a count of every rule on the Mac and then a comparison in steady replies. The profile of the cycle and the count on recorded routes replaced it, before any run: only the start of a reply misses enough.
- 2026-12-25 · Issue #131 measured the misses at the start of a process. The plan got the file of uses as its main case, before any run.

## Next step

Merge the current base with the file of uses ([PR #153](https://github.com/ddonofrio/lwie/pull/153)) and run the plan on the Mac mini.
