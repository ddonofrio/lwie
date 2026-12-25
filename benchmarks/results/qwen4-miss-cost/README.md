# What missing experts cost a Qwen4 reply in LWIE, and what a file of uses saves

Measured on 25 December 2026 for [issue #131](https://github.com/ddonofrio/lwie/issues/131), on the Mac mini with M5 Pro and 24 GiB, at commit `a3247e1a`. [QWEN4-57](../../../.agents/investigations/qwen4-57.md) holds the plan and the decision. LWIE only, no run of Splash beside it.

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
