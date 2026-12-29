# QWEN4-88 · What does a Qwen4 prompt wait for on the SSD, and what hides it?

**Status.** Confirmed · **Stage.** Used by default · **Scope.** Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompts from 512 tokens on · **Opened.** 2026-12-25

## Reason

[Issue #201](https://github.com/ddonofrio/lwie/issues/201). A second visit of a text through the server is 75 to 161 ms faster than the first at 4,000 tokens, and LWIE trails Splash by about 0.155 s there ([issue #198](https://github.com/ddonofrio/lwie/issues/198)). The first guess was that the store lacks experts the first time.

## Explanation

| Field | Record |
| --- | --- |
| Observation | In two recorded prompts of 99,000 tokens the device is idle for 144.5 and 172.8 ms between its first and last command, and 46,434 groups of n-gram rows take 1.88 and 1.91 s. In repeated prompts of 4,000 and 32,000 tokens, whose rows are cached, it is idle for 0.3 to 3.9 ms |
| Mechanism | Block 1 adds the n-gram rows of every token. The pass sends block 0 and then waits for the rows of the whole first group. Later groups have theirs long before |
| Competing explanations | Absent experts. From 512 tokens on the pass reads all of them, whatever the text, so their number is the same in each visit (1,435 at 4,000 tokens). Those of the step after the pass cost about 4 ms: 16.7 and 17.3 ms at the first visit, 13.0 and 13.4 at the second. The other parts of a first visit are not known |
| Prediction | With its cached rows dropped, a prompt of 4,000 tokens takes 70 to 140 ms longer, and the wait for rows is most of that |
| Limit of the gain | The same prompt with cached rows |
| Control | `best` twice in the same process, arms in turns |
| Falsifier | `best` with dropped rows takes less than 20 ms more at 4,000 tokens |
| Decision | The arm with the soonest first token, at the lengths where it wins on both texts and loses nothing with cached rows |

## Forms

- `Options::rows_first`: the pass asks for the experts of the later blocks once the rows are there. Before, three rooms of 32 experts compete with the small reads from the first moment
- `Options::row_readers`: more threads for the small reads
- `Options::lead`: the first half of the first group runs some blocks alone while the rows of the other half come. In the run below a prompt of one chunk went in two halves

## Results

Mac mini, M5 Pro, 2026-12-25, 20:35 to 20:44 in Madrid, at 5b200225. One process for each table, the arms in turns and in mirrored order. Swap stayed at 1,240 MB, the footprint at 19.05 GB at most. In every visit all arms of a length give the same first token with the same margin.

**First token in ms, mean of four visits, rows dropped before each.** The cached rows are those of `best`, two visits in another process. `lead-3` has only the lead, and `rows-` stands for `rows_first`.

| Arm | 1,000 tokens | 4,000 | 8,000 |
| --- | ---: | ---: | ---: |
| `best`, rows cached | 413.1 | 1,498.8 | 3,005.6 |
| `best` | 481.8 | 1,699.8 | 3,174.4 |
| `best` again | 480.5 | 1,702.0 | 3,174.8 |
| `rows` | 465.0 | 1,679.0 | 3,159.4 |
| `lead-3` | 505.4 | 1,683.7 | 3,121.0 |
| `rows-lead-2` | 492.5 | 1,678.0 | 3,136.1 |
| `rows-lead-3` | 494.7 | 1,672.2 | 3,103.8 |
| `rows-lead-4` | 498.2 | 1,655.6 | 3,081.6 |
| `rows-readers-96` | 461.4 | 1,673.1 | 3,137.0 |
| `rows-readers-192` | 460.2 | 1,674.3 | 3,145.8 |
| `rows-lead-3-readers-96` | 488.5 | 1,653.0 | 3,078.4 |

**32,000 tokens and a second text**, two and three visits, rows dropped.

| Arm | 32,000 tokens | Second text, 1,000 | Second text, 4,000 |
| --- | ---: | ---: | ---: |
| `best` | 12,407.1 | 480.6 | 1,650.2 |
| `rows` | 12,393.1 | 461.8 | 1,630.4 |
| `rows-lead-3` | 12,360.9 | 497.9 | 1,614.4 |
| `rows-lead-3-readers-96` | 12,326.8 | 488.9 | 1,593.3 |

**Rows cached**, `rows-lead-3` against `best`, two visits each: 443.5 against 413.1 ms at 1,000 tokens, 1,491.8 against 1,498.8 at 4,000, 3,025.6 against 3,005.6 at 8,000. The visits of `best` at 8,000 tokens are 15 ms apart and those of the arm 63.

**The default with cached rows**, at ef2ac2d8, 22:26 to 22:28, three visits. `rows-late` has none of the three forms. The footprint is 19.04 GB at most.

| Tokens | `rows-late` | Default | Visits of `rows-late` | Visits of the default |
| ---: | ---: | ---: | --- | --- |
| 1,000 | 407.5 | 409.5 | 406.8, 408.0, 407.8 | 406.9, 412.4, 409.2 |
| 4,000 | 1,550.8 | 1,551.1 | 1,529.0, 1,549.7, 1,573.6 | 1,531.2, 1,557.4, 1,564.7 |
| 8,000 | 3,193.8 | 3,196.7 | 3,202.0, 3,197.6, 3,181.8 | 3,212.9, 3,189.8, 3,187.4 |
| 32,000 | 12,450.1 | 12,477.1 | 12,584.9, 12,469.8, 12,295.5 | 12,654.1, 12,431.1, 12,346.1 |

**Reading of it**

- The prediction was too low. The rows cost 69 ms at 1,000 tokens, 201 at 4,000 and 169 at 8,000.
- Two halves of one chunk lose at 1,000 tokens in every arm, and with cached rows too. So a prompt of one chunk stays whole.
- The other two forms win at every length. From two chunks on, the lead adds to them.
- With cached rows the default is level up to 8,000 tokens. At 32,000 its mean is 27 ms higher, with visits up to 308 ms apart, so no difference is shown.
- `rows_first`, 96 readers and a lead of 3 became the default. A lead of 4 is 17 to 22 ms ahead of 3 with 48 readers. It was not timed with 96.

**Costs**

- With the lead, each half asks for its experts in blocks 1 to 3, so some are read twice: 1,372 against 1,279 reads at 4,000 tokens, 1,612 against 1,500 at 8,000, 6,748 against 6,620 at 32,000. They go through the rooms of the pass and take no more of the store.
- The 48 further threads start with the first prompt of 512 tokens or more and then stay. Without a batch they sleep, and a decode step uses 48 threads as before. The footprint of a process that also ran 192 readers was 19.05 GB.

**Limits**

- Of the 201 ms at 4,000 tokens, 47 are gone. The second turn takes more.
- Prompts of 512 to 1,000 tokens and those between 1,000 and 4,000 were not timed.

## Second turn: why the rows are slow, and what hides more

Mac mini, 2026-12-25, 22:14 to 22:24 in Madrid, at 33ab4bd8. Swap stayed at 1,234 to 1,235 MB, the footprint at 19.02 GB at most. Each length has the same first token and margin in every arm.

**The SSD is the limit.** `ngram_times chunks` fetches 2,048 fresh random tokens, 32,768 rows, without the engine. It also counts the bytes that the process reads from the disk. Mean ms of eight fetches, in the order of the three runs: memory free, 15 GB in use, free again.

| Threads, block | Free | 15 GB in use | Free again | MB from the disk |
| --- | ---: | ---: | ---: | ---: |
| 32, 4,096 | 152.2 | 152.8 | 154.0 | 135 to 136 |
| 48, 4,096 | 151.6 | 154.4 | 153.5 | 135 to 136 |
| 96, 4,096 | 143.7 | 143.9 | 143.1 | 135 to 136 |
| 192, 4,096 | 148.2 | 148.7 | 147.5 | 135 to 136 |
| 48, 16,384 | 171.8 | 172.7 | 172.0 | 526 to 528 |

That is 213,000 to 229,000 reads a second, all from the disk, and the same rate as inside a pass. The source of Splash states 230,000 from 32 threads on an M5 Pro (`model/SsdReaders.hpp`, 4250b866). So a fetch inside a pass is not slow, and the 36 to 46 ms of [QWEN4-37](qwen4-37.md) do not repeat. macOS probably still held those rows. That was not shown.

**What else can hide the wait.** Three changes on top of the first turn:

- `Options::rows_early`: a thread starts the fetch before the pass takes its working memory, which costs 8 to 26 ms
- A longer lead
- `Options::grow_later`: another thread gives the expert store its memory back while the first step runs. Before, every prompt waited for that before its first token, with cached rows too

First token in ms with dropped rows, three visits, two at 32,000 tokens. `rows-late` hides nothing and `first turn` is the default of the first turn. The other arms are `rows_early` with their lead, and the last one adds `grow_later` to a lead of 3.

| Tokens | `rows-late` | First turn | Lead 3 | Lead 4 | Lead 6 | Lead 8 | Lead 3, grow later |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 471.5 | 448.3 | 440.0 | 441.5 | 439.2 | 440.1 | 430.7 |
| 2,000 | 880.4 | 855.2 | 846.8 | 846.9 | 844.4 | 845.9 | 832.7 |
| 4,000 | 1,667.7 | 1,617.8 | 1,605.8 | 1,599.4 | 1,598.1 | 1,602.1 | 1,597.9 |
| 8,000 | 3,190.3 | 3,087.8 | 3,065.1 | 3,061.2 | 3,063.8 | 3,063.6 | 3,051.1 |
| 32,000 | 12,329.8 | 12,226.5 | 12,211.0 | | 12,205.9 | | 12,202.5 |
| 1,000, second text | 481.4 | 455.3 | 444.6 | | 446.1 | | |
| 4,000, second text | 1,646.7 | 1,584.5 | 1,572.1 | | 1,532.8 | | |

With cached rows, three visits:

| Tokens | `rows-late` | Lead 3 | Lead 6 | Lead 3, grow later |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 405.4 | 406.1 | 406.9 | 397.3 |
| 4,000 | 1,494.9 | 1,494.9 | 1,497.6 | 1,485.9 |
| 8,000 | 2,984.5 | 2,990.8 | 2,990.0 | 2,976.5 |

The step after the first token takes 12.1 to 13.2 ms with the memory given back before, and 12.7 to 13.3 with `grow_later`, 0.1 to 0.6 more than lead 3 beside it (at 4,000 tokens with dropped rows 0.1 less).

**Reading of it**

- `rows_early` wins at every length and on both texts, by 8 to 23 ms.
- A lead of 6 takes 39 ms more off the second text and is level with 3 on the first. A prompt of one chunk has no lead. 6 became the default.
- `grow_later` wins at every length, by 8 to 14 ms, with cached rows too. It became the default. Its sum with a lead of 6 was not timed.
- At 4,000 tokens 40 to 100 ms of the wait are left.

## Third turn: with the fan at its maximum

Mac mini, M5 Pro, 2026-12-28, 11:38 to 11:53 UTC, at d0d1733e: main at 0.58.4-alpha with every form of this entry. High Power, fan at its maximum, one text of code. **The times of the first two turns were taken with the automatic fan and are provisional. These replace them.** Four processes for new texts and four for cached rows, arms in mirrored order, two visits each after one that is left out. All eight count as accepted by [steady.py](../../benchmarks/steady.md). Median of eight visits, lowest and highest in brackets, first token in ms.

| Tokens | Before | Three blocks ahead | Six, the default | Before, rows cached | Default, rows cached |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 433.6 (432.3 to 435.6) | 394.5 (393.0 to 395.5) | **394.0 (392.9 to 395.1)** | 367.8 (367.0 to 371.3) | 358.9 (358.6 to 359.7) |
| 4,000 | 1,458.9 (1,456.0 to 1,461.8) | 1,387.0 (1,385.5 to 1,389.6) | **1,371.4 (1,369.0 to 1,374.2)** | 1,330.9 (1,328.1 to 1,338.6) | 1,326.3 (1,324.2 to 1,336.1) |

- **The default takes 39.6 ms (9.1%) off a new text of 1,000 tokens and 87.5 ms (6.0%) off one of 4,000**, against `rows-late`, which has none of the forms. No visit of one arm reaches the range of the other.
- **With cached rows** it takes 8.9 ms (2.4%) off 1,000 tokens. At 4,000 the ranges overlap, so no difference is shown.
- **Six blocks ahead beat three by 15.6 ms at 4,000 tokens.** At 1,000 the prompt has one chunk and no lead.
- **A smaller first part loses.** `Options::first` cut the first chunk after 512 or 1,024 rows, so that its n-gram rows came sooner. With 512 rows the first token took 410.4 and 1,419.2 ms, and with 1,024 rows 1,401.7 at 4,000 tokens. Each part reads the absent experts of its blocks again: 1,238 reads against 1,124 at 1,000 tokens, where the SSD already limits the prompt. The option left the code with this turn.
- The step after the first token takes 12.1 to 12.3 ms at 1,000 tokens against 11.7 to 11.9 before, and 12.6 to 12.7 against 12.2 to 12.4 at 4,000. That is 0.4 ms of the gain back.
- All arms of a length give the same first token with the same margin. The footprint is 18.86 GB at most, 0.01 more than `rows-late`. Swap stayed at 580 MB.
- At 4,000 tokens the device is still idle for 40 ms, against 128 before.

## Evidence

- All 86 device tests of the library, `prompt`, `prefix`, `ngram`, `expert_slots`, `speculation_device` and `draft_run` pass on the Mac mini at d0d1733e. Raw output of the third turn: `~/lwie-rows-results` and `~/lwie-rows-results-2` there. [The script](../../benchmarks/results/qwen4-prompt-rows/turn.sh)

- `the_order_of_the_first_group_changes_no_bit` and the tests of the n-gram store pass on the Mac mini at 5b200225, and at ef2ac2d8 with the three forms on by default: groups of one, two and three chunks, with `lead` from 0 to every block, at the start of a session and after 20 tokens
- At ef2ac2d8 the 39 device tests of the library, `prompt`, `ngram` and `long` pass there too
- At 33ab4bd8 the device tests of `prompt`, `ngram` and `expert_slots` pass, with `rows_early` on and `grow_later` off
- Raw output: `~/lwie-router-results/rows`, `rows-2` and `rows-203` on the Mac mini
- The first records are in `~/lwie-prompt-results/turn-2/long.tsv`, `~/lwie-prompt-results/turn-3/joint-99000.tsv`, `~/lwie-router-results/overlap` and `~/lwie-prompt-turn/late` there. One visit each at 99,000 tokens

## History

- 2026-12-25 · Opened from recorded runs. `plain_step prompt` drops the first visit of a text, so its published times up to 32,000 tokens leave this wait out.
- 2026-12-25 · Confirmed. The three forms are on, the lead only from two chunks on.
- 2026-12-25 · The SSD limits the rows. `rows_early`, a lead of 6 and `grow_later` are on.
- 2026-12-28 · Timed again with the fan at its maximum. The gain repeats, a lead of 6 stays, and the smaller first part lost and left the code.
- 2026-12-28 · Leads of 8 and 10 bring nothing at 4,000 new tokens: 1,371.9 and 1,373.3 ms against 1,370.6 with 6, medians of eight visits, and slower than 6 in six and eight of them. They read 66 and 131 more experts. 6 stays.

## Next step

The device is still idle for 40 ms at 4,000 tokens with new rows. A longer lead does not hide them.
