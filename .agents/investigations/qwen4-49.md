# QWEN4-49 · Which experts are worth reading before a block of Qwen4 asks for them?

**Status.** Open · **Stage.** Integrated, off · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, one sequence, the speculation loop · **Opened.** 2026-12-24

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
- **Missing.** Every figure on today's engine.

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

## Result on the engine of 25 December

48 processes on an M5 Pro, 16 pairs for each arm against passes without guesses. Every arm had 16 rooms, one process ran one arm, and the store started without saved uses. Each process gave 256 tokens of one kind and then 256 of the other. The texts were equal in every pair. [The full table](https://github.com/ddonofrio/lwie/issues/107#issuecomment-8195561404) has the ranges.

| Median difference, ms | `next-block:misses=4` | `next-block:misses=4:most=2` |
| --- | ---: | ---: |
| First reply: prompt | -58 | -57 |
| First reply: 256 tokens | -26 | -36 |
| First reply: both | **-86**, 2.6% | **-95**, 2.8% |
| Second reply: prompt | -11 | -11 |
| Second reply: 256 tokens | +2 | -2 |
| Second reply: both | -8 | -11 |

- **The gain is real there**, in 16 of 16 pairs of the first reply.
- **Two thirds of it came from the prompt**, which that engine read in verify passes. Today's engine reads a prompt with [a pass of its own](../../modules/apple-m5-pro/qwen4/prompt-pass.md) that has no guesses, so that part cannot come back as it is. What can remain is the part of the 256 tokens.
- **Not in these figures:** the price of the rooms, saved uses, today's store that misses fewer experts, and [the small reads that keep the SSD awake](../../modules/apple-m5-pro/qwen4/expert-store.md).

## Plan of the runs on today's engine, fixed before the first

1. **Tests on the device.** `expert_step`, `verify` and `expert_ahead`. Nothing is timed before all pass.
2. **Arms.** `1x4r` without `--ahead`, which is the control, and with `--ahead 16`: `1x4r`, `1x4r@next-block:misses=4` and `1x4r@next-block:misses=4:most=2`. The second one gives the price of the rooms. One arm a process, as the slots differ between the first arm and the others.
3. **Texts.** The four pairs of the first runs: 256 tokens of one kind and then 256 of the other, launch sampling, the same seeds in every arm of a round. Texts that differ inside a round stop the comparison.
4. **Two starts.** With a copy of a file of uses, which no run changes, and without one.
5. **The figures.** The prompt, the 256 tokens and their sum, paired within a round, for the first and the second reply. Beside them the missing experts, the guesses read, used and late, and the mean time of a needed read.
6. **The decision.** The rule that takes less time than the control goes on where it does, whatever the size of the gain. A last run of 1,024 tokens has to show no loss there.

## History

- 2026-12-24 · Opened with the rules, the rooms, the priority of needed reads and the count, before any run on a Mac.
- 2026-12-24 · The kernels ran as C++ on a CPU, with a host that answers while they wait. A small model gives the same bits with five rules as without read-ahead, and misses the same experts. This says nothing about speed, nor about the memory order of the chip.
- 2026-12-24 · The first plan had a count of every rule on the Mac and then a comparison in steady replies. The profile of the cycle and the count on recorded routes replaced it, before any run: only the start of a reply misses enough.
- 2026-12-25 · Issue #131 measured the misses at the start of a process. The plan got the file of uses as its main case, before any run.
- 2026-12-29 · The Mac timed the branch of the first plan, which wins at the start of a reply. The rules, the rooms and the priority of needed reads moved to today's engine, off by default. There a block has one way less to get a missing expert into its slot, so a guess always waits in its room in the order of the file, as an expert that was just read.

## Next step

Run the plan on today's engine.
