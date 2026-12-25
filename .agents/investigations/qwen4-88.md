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

- Of the 201 ms at 4,000 tokens, 47 are gone. A group of rows takes 36 to 55 µs inside a pass, against about 11 in [QWEN4-37](qwen4-37.md), beside expert reads too. The cause is not known.
- Prompts of 512 to 1,000 tokens and those between 1,000 and 4,000 were not timed.

## Evidence

- `the_order_of_the_first_group_changes_no_bit` and the tests of the n-gram store pass on the Mac mini at 5b200225, and at ef2ac2d8 with the three forms on by default: groups of one, two and three chunks, with `lead` from 0 to every block, at the start of a session and after 20 tokens
- At ef2ac2d8 the 39 device tests of the library, `prompt`, `ngram` and `long` pass there too
- Raw output: `~/lwie-router-results/rows` and `rows-203` on the Mac mini
- The first records are in `~/lwie-prompt-results/turn-2/long.tsv`, `~/lwie-prompt-results/turn-3/joint-99000.tsv`, `~/lwie-router-results/overlap` and `~/lwie-prompt-turn/late` there. One visit each at 99,000 tokens

## History

- 2026-12-25 · Opened from recorded runs. `plain_step prompt` drops the first visit of a text, so its published times up to 32,000 tokens leave this wait out.
- 2026-12-25 · Confirmed. The three forms are on, the lead only from two chunks on.

## Next step

Find why the rows take four times as long inside a pass. Then time leads of 4 and 6 again.
