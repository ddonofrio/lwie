# QWEN4-57 · What makes a missing Qwen4 expert cost 0.36 to 0.47 ms in a pass, and how much of it can go?

**Status.** Confirmed, except for the reader threads, which were falsified · **Stage.** Device · **Scope.** Routed experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro with 24 GiB, the expert step with the store · **Opened.** 2026-12-24

## Reason

[Issue #131](https://github.com/ddonofrio/lwie/issues/131). A pass of 4 rows at the start of a recorded sequence missed 5.8 experts and took about 2.1 ms more than with every expert in memory ([issue #84](https://github.com/ddonofrio/lwie/issues/84)).

## Explanation

| Field | Record |
| --- | --- |
| Observation | On an idle Mac the store reads 1, 2, 4 and 8 experts in 0.40, 0.67, 1.17 and 2.12 ms ([QWEN4-35](qwen4-35.md)). A line through them has about 0.15 ms that do not depend on the number and 0.25 ms for each expert, which is 6.9 GB/s, the rate of the first fill. In a pass an expert costs about as much as that read alone, although the resident experts of the block run meanwhile |
| Mechanism | The fixed part holds the wake of two sleeping threads and the latency of the SSD. In a pass the threads have slept for some milliseconds, so their cores and the SSD may be slower to start than back to back. Threads that watch instead of sleeping, and a higher class of service, take the wake away. Competing explanation: the fixed part is the SSD alone, and then only fewer missing experts help |
| Prediction | A read after a pause of 3 ms takes at least 0.03 ms longer than back to back. Two threads that watch take at least 0.03 ms from a read of one expert after a pause, and at least 0.1 ms from a pass of 4 rows with 5.8 missing experts. A higher class of service adds nothing to that |
| Limit of the gain | About 0.15 ms for each block that waits. The 0.25 ms of the bytes stay with any division of the read |
| Control | The threads as they are, which sleep between reads, in the same process and on the same experts |
| Inputs | The first file of the model and the recorded routes of [issue #49](https://github.com/ddonofrio/lwie/issues/49) and [issue #43](https://github.com/ddonofrio/lwie/issues/43) |
| Invariants | Replacement, slots and results do not change. |
| Falsifier | No arm shortens the passes with misses by more than the 95% interval of the paired difference |
| Measurement | Below |
| Decision | An arm becomes the default if it shortens the pass with misses at 1 and at 4 rows and lengthens no pass without misses. What a watching thread costs in power is not measured |

## Plan of the runs, fixed before the first

1. **One read at a time.** `expert_store spans`: 16, 64, 256, 544 and 1,024 KiB, back to back and after pauses of 0.3 and 3 ms, 1,000 rounds. It shows the latency of the SSD and its rate without any other thread.
2. **A request.** `expert_store reads --pause 3000 --awake 0,2 --urgent 0,1`, 1, 2, 4 and 8 experts, 500 rounds with two seeds, and once more with `--pause 0`. The figure is the time to the last byte, when a kernel that waits goes on.
3. **The pass.** `expert_step_time --rounds 0 --miss-arms 0 --awake 0,2 --urgent 0,1 --slots 8866 --miss-rows 1,4`, on the same tokens as in QWEN4-36. Every arm misses the same experts, so the passes are paired. The table gives the time of a read inside a pass.
4. **The passes without misses**, with the winner, against the control.
5. **A fresh process.** `speculate` on each of the four prompts of [issue #42](https://github.com/ddonofrio/lwie/issues/42), 256 tokens, one process for each reply, without `--uses` and with a file of uses from the four long sessions of issue #49, in the order ABBA. The figures are the reads and the rate of the reply, and the time to load. A third arm starts with no file and writes one after the reply (`--uses NEW --learn`), against the arm without `--uses`: it shows whether keeping the file costs speed. The uses are counted in every arm, also without a file. `speculate` prints the time of the write. The prediction is that the file saves at least 300 reads and 0.1 s in each reply. It is falsified if the rate of any prompt falls. The sessions answer other prompts, of 90 to 125 tokens. The texts of issue #43 stay out, because they are replies to the four measured prompts. A figure of this arm always names the texts that the file has seen.

## What a reply reads at its start

The thread of [issue #49](https://github.com/ddonofrio/lwie/issues/49) counts this on the recorded routes, for the part of issue #131 on the content of the store. The [plan, every arm and the tables](https://github.com/ddonofrio/lwie/issues/131#issuecomment-8045465959) are in the issue. Mean experts read in the first 256 tokens of eight replies, one-row passes, least recently used, 8,866 slots, each reply scored without its own uses:

| Store before the prompt | Without the prompt's experts | With those of its last 64 tokens |
| --- | ---: | ---: |
| A fresh process, first fill alike for every block | 1,092 | 650 |
| A fresh process, filled by the uses of the other replies | 185 | 142 |
| The same, with uses of the other kind of text only | 565 | 327 |
| As a reply of another kind left it | 610 | 390 |
| As a reply of the same kind left it | 238 | 177 |

The fill by uses reads fewer in all eight replies, so it is built: `SavedUses` ranks an expert by the sum over the replies of 1 − exp(−uses per token × 256). A reply of fewer than 256 tokens weighs by its length, and past some weight the earlier replies count half. A second count, below, scored both rules. A refill between requests helps after another kind of text and loses in four of eight replies after the same kind, so it waits.

### How fast the file forgets

The same thread scored files that had seen 200 to 263 replies of the other kind of text, and then some of the scored kind. Mean of eight replies with 16 random histories each, first 256 tokens, without the prompt's experts. "Mixed" is a history of both kinds, "steady" one of the scored kind alone.

| Earlier replies count half past | 1 new reply | 2 | 4 | 8 | 16 | 32 | Mixed | Steady |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 345 | 298 | 249 | 212 | 179 | 162 | 246 | 142 |
| **16** | 410 | 333 | 274 | 235 | 202 | 172 | 233 | 138 |
| 32 | 484 | 403 | 320 | 265 | 227 | 199 | 229 | 136 |
| 64, as built first | 547 | 483 | 400 | 319 | 258 | 226 | 225 | 134 |
| never | 588 | 581 | 562 | 514 | 433 | 348 | 222 | 135 |

- **The rule fixed before the count picks 64**, because 16 reads 3% to 5% more than the best with a mixed or steady habit, and the rule allowed 2%.
- **The file uses 16 all the same, a choice made after seeing the count.** It costs 4 to 14 reads at a start without a change of habit, and saves 54 to 150 at each start after one, in all eight replies.
- Each kind has only two to four source texts, which favors a short memory. So 8 is not used, and 32 would be the careful choice.
- For short replies, the weight by length, a weight of 1 and pooled uses differ by at most 5 reads on average. The weight by length stays.

## Evidence

- Code: [the reads](../../modules/apple-m5-pro/qwen4/compute/src/expert_store/files.rs), [the store's program](../../modules/apple-m5-pro/qwen4/compute/examples/expert_store/main.rs) and [the timing of the step](../../modules/apple-m5-pro/qwen4/compute/examples/expert_step_time/main.rs)
- Tests: [the file of uses](../../modules/apple-m5-pro/qwen4/compute/tests/expert_uses.rs)
- Records: [every reply, and the tables of the reads and passes](../../benchmarks/results/qwen4-miss-cost/README.md)
- **Missing.** The passes without misses, step 4, because no arm won. The program has no such arms either.

## Results

Run on 25 December 2026 at `a3247e1a`, on the Mac mini, without a change of the plan.

| Prediction | Result |
| --- | --- |
| A read after a pause of 3 ms takes at least 0.03 ms longer | Holds. One expert takes 0.477 ms in place of 0.392, and one read of 16 KiB 0.170 in place of 0.110 |
| Two threads that watch take at least 0.03 ms from it, and 0.1 ms from a pass of 4 rows | **Falsified.** The read changes by +0.002 and +0.005 ms (two seeds), the pass by +0.04 ± 0.05 ms |
| A higher class of service adds nothing | Holds |
| The file of uses saves at least 300 reads and 0.1 s in each reply | Holds. It saves 794 to 1,233 reads. The means are 0.13 to 0.25 s shorter, and the closest pair of visits 0.107 s. No prompt has a lower rate |
| Keeping the file costs no speed | Holds for the replies with equal text, within 0.3%. The write takes 0.33 to 0.63 ms, once 5.2 ms |

**The mechanism was wrong.** The thread of `spans` never sleeps and still pays 0.06 ms after a pause of 0.3 ms. So the pause slows the way to the SSD and not the wake of the threads.

**Limits.** With the launch's sampling the clock chooses the rows, so only one reply with the file has the text of its control. It took 12.6% less time. Two visits of each arm do not give the gain of one prompt closely. At one row two arms look 0.08 to 0.09 ms faster, but the first visit of the control was slow and its second equals theirs.

## Decision

- **The file of uses is on for normal use.** The engine takes a path, and the service gives one by default. A comparison with Splash has its main figure without the file.
- **Threads that watch and the higher class of service are out**, with their code. `a3247e1a` keeps it.
- **Small reads keep the SSD awake while passes run.** The pause is what costs, so one page is read every 100 µs. The prediction, fixed before the run, was at least 0.03 ms from a read of 544 KiB after 3 ms. It took 0.063 ms away (0.280 to 0.217). A pass of 4 rows that reads became 0.28 ± 0.05 ms shorter, a pass that reads nothing did not change, and two replies with equal text took 1.4% and 1.5% less time. Every 200 µs gains less. The engine's own form, held for each pass and 20 ms after it, took 0.7% and 1.7% off the first reply of a process and 0.7% and 0.4% off later replies, which hardly miss, so it stays on by default (`engine::Settings::awake`). What it costs in energy is below.

**Before the plan.** The thread of issue #84 read the store's own counters in its passes with 8,866 slots and pieces of 512 KiB, on commits `fff53e1` and `14b8d30`. A read took 0.498 and 0.506 ms in the two visits at 1 row, with 1.28 reads and 1.22 waits in a pass, and 0.533 and 0.525 ms at 4 rows, with 5.12 and 4.50. On an idle Mac the same setting reads one expert in 0.425 ms and two in 0.702. So a read inside a pass takes about 0.07 ms longer than back to back. The pause before it and the work of the device beside it can both be the cause, and the plan tells them apart: `reads --pause` has the pause without the device.

## History

- 2026-12-24 · Opened with the arms, before any run.
- 2026-12-25 · Every step but the fourth ran. The file of uses pays, the reader threads do not.
- 2026-12-25 · The count of the file's two rules. Earlier replies count half past a weight of 16 instead of 64.
- 2026-12-25 · Second turn, at `ece8b436`. The small reads pay and are on.
- 2026-12-25 · Third turn, at `4611dff5`. The engine's own form of the small reads gains 0.4% to 1.7% and loses nowhere.
- 2026-12-25 · Fourth turn, at `ec9f0903`. The small reads save 0.9 ± 0.3% again. The process uses 7.8% more energy, the machine shows no clear change, and they stay on.
- 2026-12-25 · Fifth turn, at `c17c9f25`. All 227 device tests pass. The records show where the gain arises, and a hold only after misses is closed.

## The energy of the small reads

The two sessions disagree because every process is a level of its own: processes with the same setting differ by up to 8% in the system's counter, while the difference within a pair of processes keeps the same size from reply to reply, in three of four pairs within 1 to 2 points. With processes as the unit, 3% would take about 20 pairs of processes. So one process now runs both arms, `speculate --arms 1x4rq,1x4r`, where `q` leaves the small reads out. The counter reads the energy of the process just before and after a reply, and holds neither the device nor, as far as is known, the SSD. [`system_power.py`](../../benchmarks/system_power.py) therefore also logs the power of the whole machine.

Fixed before the run: two prompts, three processes each, 12 visits, 256 tokens, so 72 pairs with equal texts in about 8 minutes. With the largest spread within a process so far, 3.5% for a pair, the mean has an error of ±0.8%. The figure that decides is the energy of the machine for a reply, over all pairs.

- The upper end of its interval is at most +1%: the small reads stay on by default.
- Its lower end is above 0: they are off by default.
- Anything else is unresolved: they are off by default until more pairs settle it.

**Result.** The rule would turn them off, and the default stays on all the same. The machine takes +0.5 ± 0.6% over 66 pairs. The upper end, 1.06%, misses the limit, and the interval holds zero. The other six pairs, the first of each process, are misread, because the sensor gives a new value only once a second and had not followed yet. With them the figure is +6.9 ± 5.0%. The counter of the process gives +7.8 ± 1.9%, in five of six processes about +9%. The time falls by 0.9 ± 0.3% over all pairs. [The table](../../benchmarks/results/qwen4-miss-cost/README.md#what-the-small-reads-cost-in-energy) has each figure.

**The rule was set aside after the run was seen**, by the review of the pull request and the coordinator. The +1% was this journal's own limit. Rule 1 of [AGENTS.md](../../AGENTS.md) asks for the fastest verified configuration, and no document makes energy a condition of a default.

Two limits of the run. The second reply of a pair repeats the text of the first and so reads no expert, which the alternating order evens out over the pairs. In the first process the counter gave less energy with the small reads up to visit 8 and more from visit 9 on. The cause is not known, and it may be the same as in the session that gave 8% to 9% less.

## Next step

**Small reads only while experts are missing: closed by a count, not built.** [The table](../../benchmarks/results/qwen4-miss-cost/README.md#where-the-gain-of-the-small-reads-arises) splits the gain of about 0.1 ms in a cycle. Half of it, 0.052 ms, is the host that hears the end of a pass sooner while a thread is awake. The other half, 0.049 ± 0.032 ms, is the rows of the n-gram table. The missing experts give about 0.015 ms by the isolated reads, not visible here. A hold after a miss would cover 47% of a later reply's time to help 65% of its misses, and lose most of the gain. Only the first reply of a process misses enough, and there the hold would cover 92% of the time.

**What could replace the small reads for less energy.** A host that polls for the end of a pass takes the first half, which [issue #123](https://github.com/ddonofrio/lwie/issues/123) has written. Then the reads are only needed from the end of a pass until the next pass has its n-gram rows, about an eighth of a cycle. So the next run of issue #123 on the Mac should have the arm `q` beside its own. If the 0.052 ms are gone there, build the short hold. **Answer, 2026-12-25:** that run cannot tell. With commands before their turn, leaving the reads out changed a cycle by +4.3% (-0.4% to +12.0%, 12 pairs of 512 sampled tokens, most of it from one text). Those commands stay off, because they gain no speed and take more energy. So the small reads stay as they are.
