# What missing experts cost a Qwen4 reply in LWIE, and what a file of uses saves

Measured on 25 December 2026 for [issue #131](https://github.com/ddonofrio/lwie/issues/131), on the Mac mini with M5 Pro and 24 GiB, at commit `a3247e1a`, and for the small reads at `ece8b436`, `4611dff5` and `ec9f0903`. [QWEN4-57](../../../.agents/investigations/qwen4-57.md) holds the plan and the decision. LWIE only, no run of Splash beside it.

## The first 256 tokens of a new process

One process for each reply, 8,866 slots, the settings and the four prompts of the first rate of [issue #90](https://github.com/ddonofrio/lwie/issues/90), temperature 1. Each arm ran twice for each prompt, in the order A B C C B A. Means of the two visits. The rate leaves out the prompt.

| Prompt | Arm | Tokens per second | Time of the prompt, s | Experts read, prompt included | Experts read after the first token |
| --- | --- | ---: | ---: | ---: | ---: |
| `code` | A, no file | 122.7 | 0.932 | 1,570 | 888 |
| | B, with the file | 135.9 | 0.767 | 481 | 181 |
| `code-new` | A | 110.1 | 0.758 | 1,696 | 1,089 |
| | B | 123.6 | 0.625 | 497 | 203 |
| `prose` | A | 114.6 | 0.814 | 1,158 | 552 |
| | B | 125.7 | 0.706 | 338 | 88 |
| `prose-new` | A | 113.3 | 0.836 | 1,378 | 735 |
| | B | 120.4 | 0.710 | 555 | 218 |

- **The file of B has seen only the four long sessions of [issue #49](https://github.com/ddonofrio/lwie/issues/49)**, two of code and two of prose. They answer other prompts.
- **Both visits with the file beat both visits without it, on every prompt.** The rate is 6% to 12% higher, and the prompt takes 0.11 to 0.17 s less.
- **Seven of the eight B replies have another text than A.** The time of a cycle chooses its rows, so the same seed does not give the same text. Two visits of an arm are too few to tell the gain of one prompt closely. The one B reply with the text of A, on `code`, took 1.816 s against 2.078 and 2.080, 12.6% less.
- **A third visit with the file, at `ece8b436`**, gave 140.6, 127.4, 121.2 and 109.4 tokens per second. The last one, on `prose-new`, is below both visits without the file (112.3 and 114.4). Its text needed 113 cycles against 98 and 92. A cycle took 20.6 ms with the file and 23.2 to 24.2 without, so the cycles are shorter in every visit, and the rate also depends on the text that was drawn.
- **This is the start of a new process only.** A longer reply gains less for each token, because the store fills with its own experts.
- **Keeping the file does not slow a reply.** Arm C starts with no file and writes one after the reply. Its five replies with the text of A took the same time within 0.3%. The write comes after the last token and took 0.33 to 0.63 ms, and 5.2 ms once in eight.
- Loading took 3.2 to 5.3 s in every arm. The process reached at most 18.40 GB, below the ceiling of 20.03 GB, and swap did not grow.

[replies.tsv](replies.tsv) has every visit. Equal values of `text` are equal replies.

## Reads

Milliseconds of one read at a time from one thread that never sleeps, medians of up to 1,000, after a pause without reads.

| Pause | 16 KiB | 64 KiB | 256 KiB | 544 KiB | 1,024 KiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0.110 | 0.127 | 0.162 | 0.225 | 0.294 |
| 0.3 ms | 0.167 | 0.184 | 0.217 | 0.282 | 0.338 |
| 3 ms | 0.170 | 0.187 | 0.221 | 0.286 | 0.340 |

- **A pause costs a read about 0.06 ms**, already after 0.3 ms and at every size. No thread wakes in this test, so the system's path to the SSD or the SSD itself is slower to start.
- One missing expert arrives in 0.392 ms back to back and in 0.470 to 0.477 after 3 ms.

## Small reads that keep the SSD awake

A thread reads one page of 16 KiB, sleeps for 100 µs, and so on. Medians of 500 reads, in milliseconds:

| Pause before the read | 16 KiB, without | 16 KiB, with | 544 KiB, without | 544 KiB, with |
| ---: | ---: | ---: | ---: | ---: |
| 0.05 ms | 0.087 | 0.082 | 0.213 | 0.209 |
| 0.2 ms | 0.095 | 0.088 | 0.221 | 0.215 |
| 3 ms | 0.152 | 0.089 | 0.280 | 0.217 |

| What | With a page every 100 µs | Every 200 µs |
| --- | ---: | ---: |
| One missing expert after 3 ms, 0.464 ms without | -0.057 ± 0.010 ms | -0.012 ± 0.010 |
| Pass of 1 row that reads, 151 passes | -0.138 ± 0.023 ms | -0.105 ± 0.023 |
| Pass of 1 row that reads nothing, 89 passes | +0.002 ± 0.018 ms | -0.001 ± 0.017 |
| Pass of 4 rows that reads, 57 passes | -0.281 ± 0.048 ms | -0.195 ± 0.048 |

Paired differences with 95% of their error, 8,866 slots. Only three passes of 4 rows read nothing, too few for a figure.

Whole replies of 256 tokens in fresh processes, a `repeatable` request, so every visit to a prompt has the same text and the same reads. Order: without, with, with, without. All stores were filled by the file of uses.

| Prompt | Without, s | With, s | Mean | Energy of the process, without and with |
| --- | ---: | ---: | ---: | ---: |
| `code` | 1.815 / 1.842 | 1.812 / 1.792 | -1.4% | 5.82 and 5.32 J |
| `prose-new` | 2.185 / 2.172 | 2.145 / 2.146 | -1.5% | 6.64 and 6.12 J |

- Both visits with the small reads beat both without. The closest pair, on `code`, is 0.003 s apart.
- The prompt also takes 0.02 s less.
- In these runs one hold lasted for the whole reply.

**The engine's own form**, at `4611dff5`, holds the reads during each pass and for 20 ms after it. The store had 9,335 slots. One process gave four replies of 256 tokens, and the order of the processes was without, with, with, without. All four processes of a prompt gave the same texts and read the same experts.

| Prompt | Replies | Experts read in a reply | Without, s | With, s | Change | Pairs that were faster |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `code` | the first of a process | 235 | 1.924 | 1.910 | -0.7% | 2 of 2 |
| | the next three | 26 to 56 | 1.971 | 1.957 | -0.7% | 6 of 6 |
| `prose-new` | the first of a process | 314 | 2.066 | 2.031 | -1.7% | 2 of 2 |
| | the next three | 17 to 44 | 2.011 | 2.003 | -0.4% | 4 of 6 |

- **A store that hardly misses does not lose.** Its gain is within the noise on `prose-new`, where the two pairs of processes disagree.
- The time of the reads is shorter in all 16 pairs, by 17 to 22 ms in a first reply and by 4 ms in a later one.
- **The energy is unclear here.** The system counted 8% to 9% less for the process in the runs before, and here 1% more on `code` and 11% more on `prose-new`. The system's processor time is up to 0.3 s higher in 10 s of replies and loading. Whether the counter holds the SSD's energy is not known.
- The prompt's time changes by less than 0.01 s. These prompts have 43 and 49 tokens, so long ones are not covered.

[awake.tsv](awake.tsv) and [awake-passes.tsv](awake-passes.tsv) have every visit.

### What the small reads cost in energy

At `ec9f0903`, six processes, three for each of the two prompts, each with 12 visits of both arms in the order ABBA. Replies of 256 tokens, the two of a pair with equal texts. The power of the machine is the key PSTR of the sensor controller ([system_power.py](../../system_power.py)). Differences of the arm with the small reads, with 95% of their error:

| Figure | All 72 pairs | Without the first of each process, 66 pairs |
| --- | ---: | ---: |
| Time of the reply | -0.9 ± 0.3% | -0.7 ± 0.2% |
| Energy that the system counts for the process | +7.0 ± 1.9% | +7.8 ± 1.9% |
| Energy of the machine | +6.9 ± 5.0% | +0.5 ± 0.6% |

- **They stay on by default, with this known cost.** The machine shows no clear change. The rule fixed before the run asked for proof of at most +1% and did not get it; [QWEN4-57](../../../.agents/investigations/qwen4-57.md#the-energy-of-the-small-reads) says why it was set aside.
- The sensor gives a new value only once a second. It had not followed yet in the first reply of each process, which read 32 to 36 W against about 65 later. So the second column was added after seeing the data, and the machine's energy is the less exact figure of the two.
- A reply takes about 108 J from the whole machine and about 5 J by the counter of the process. The 7% to 8% are therefore about 0.4 J.
- The figures of the machine use the mean power after 0.7 s and the time after the prompt, computed from the rounded values in [awake-energy.tsv](awake-energy.tsv).
- The second reply of each pair repeats the text of the first and finds all its experts in the store, so in each pair only one arm reads. The alternating order evens this out.
- Memory reached 19.25 GB with 9,335 slots, and swap did not change.

### Where the gain of the small reads arises

From the same replies without the first visit of each process, 66 pairs, in milliseconds of a cycle of about 18.5. The first reply of a pair reads from the SSD. The second repeats its text and reads nothing.

| Part | Without | With | Saved |
| --- | ---: | ---: | ---: |
| From the end of the device's work to the host's result, replies that read nothing | 0.229 ± 0.002 | 0.177 ± 0.003 | 0.052 |
| Rows of the n-gram table, replies that read | 0.379 ± 0.019 | 0.330 ± 0.026 | 0.049 ± 0.032 |
| Missing experts, 0.25 in a cycle | 0.090 ± 0.021 | 0.097 ± 0.020 | not visible |

- **Half of the gain has nothing to do with the SSD.** The host hears sooner that a pass has ended while a thread is awake.
- A miss costs 0.36 ± 0.08 ms of a pass without the small reads and 0.39 ± 0.08 with them. The reads of 0.06 ms less that the isolated test shows would save 0.015 ms in a cycle here, below what this can resolve.
- In the first reply of a process with a file of uses the misses are 1.05 in a cycle, so there their share is about four times as large.

**How much of a reply a hold after a miss would cover.** The reads would run from a pass that misses until N passes in a row miss none. "Later" are the replies after the first of a process.

| Replies | Passes that miss | N | Time held | Misses in the held passes |
| --- | ---: | ---: | ---: | ---: |
| 256 tokens, first | 52.1% | 1 | 52% | 50% |
| | | 4 | 92% | 92% |
| 256 tokens, later | 17.5% | 1 | 18% | 30% |
| | | 4 | 47% | 65% |
| 1,024 tokens, first, [issue #90](https://github.com/ddonofrio/lwie/issues/90)'s | 53.9% | 1 | 55% | 75% |
| | | 4 | 88% | 90% |
| 1,024 tokens, later | 25.5% | 1 | 26% | 48% |
| | | 4 | 61% | 79% |

## Reader threads that stay awake

| Passes with 8,866 slots | 1 row, visits, ms | 4 rows, visits, ms |
| --- | ---: | ---: |
| Threads that sleep between reads | 4.265 / 4.137 | 9.582 / 9.609 |
| A higher class of service | 4.097 / 4.127 | 9.577 / 11.609 |
| Two threads that watch | 4.099 / 4.143 | 9.574 / 9.690 |
| Both | 4.104 / 4.133 | 9.609 / 9.553 |

- **No form is faster.** At one row the paired differences of 0.08 to 0.09 ms come from the first visit of the control, which ran first. Its second visit agrees with the others.
- The visit of 11.609 ms had slow reads, 0.933 ms each against 0.49 to 0.52. The cause is not known.
- After a pause of 3 ms, reads of one expert differ by at most 0.007 ms between the forms. Back to back the threads that watch are 0.01 ms slower.
- The code of these forms is in commit `a3247e1a` and was taken out afterwards.
