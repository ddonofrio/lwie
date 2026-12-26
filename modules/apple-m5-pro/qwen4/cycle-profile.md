# Where a cycle of LWIE spends its time

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the module](README.md) · Journal entry [QWEN4-66](../../../.agents/investigations/qwen4-66.md) · [Issue #128](https://github.com/ddonofrio/lwie/issues/128)

This profile takes a decode cycle of LWIE apart as [the profile of Splash](splash-profile.md) does with the reference engine. [The figures](#figures) are of 08d10a2 on the Mac mini.

## What it measures

A profile has two parts, so that the clocks and the cuts of the second cannot change the first.

1. **The reply as it is.** The speculation loop notes the start and end of every command on the device and of every part of the host's work, on one clock. No command, kernel or order changes. It adds about a dozen clock readings to a cycle, and two for each block that waits for an expert. Without a profile it adds a few tests of an empty option.
2. **The same passes again.** The program goes through the recorded rows a second time. Each pass first runs once to bring its experts into memory. Then it runs twice as it is, and once with each part in a command of its own. Every way has to give the same scores, bit by bit, and the tokens of the reply have to be among the best ones of their rows.

| Figure | Where it comes from |
| --- | --- |
| Cycle, rows, tokens, missing experts | The reply. A cycle runs from the commit of one draft to the next |
| Time without a command | The gaps between the commands of the reply |
| Its reason | What the host did in each gap: `experts` while it served one, a part of its work, or `command start` and `command end`, the way of a command to the device and of the news of its end back |
| Wait inside a pass | The pass of the reply less the same pass with its experts in memory. Both count only the time with a command. A kernel waits there, so no command shows it. It also holds the conversion of the experts just read |
| Stages | Each part of a pass alone, the commit and the draft |
| The host's work | The parts of the first run. The fetch and the experts run beside the device |

**The wait has a control.** A replay runs right after the same pass, so it also finds the weights, the caches and the slots just used, and nothing reads the SSD beside it. A pass that missed no expert shows what that alone saves: its difference should be zero. The reader prints it by rows beside the passes that did miss, and the time in which the host served experts. The wait less its control cannot be much more than that time and the conversion.

**Lost cycles count apart.** A pass whose expert came too late runs a second time, and the loop keeps the commands of that run only. Such a cycle is in none of the figures but its own two, and the replay leaves it out.

Splash's figure *without work* is the time without a command plus the wait inside a pass.

## Side by side

The engines cut their work at different places, so [the reader](../../../scripts/cycle_profile.py) compares sums.

| Stage | Parts of LWIE | Parts of Splash |
| --- | --- | --- |
| Dense products and stream mixes | `Mixes`, `RecurrentProducts`, `AttentionProducts` | Mixer projections, hyper-connections |
| Experts | `Experts` | Expert passes, repack, routing, combine |
| Recurrent step | `Recurrent` | Recurrent |
| Attention and its index | `Attention` | Attention, sparse index |
| N-gram, embedding and row copies | `Embedding`, `Ngram` | N-gram table, position tables and row copies |
| Draft | The run of the draft | Draft |
| Head, selection and commit | `Head`, the commit | Head, selection and commit |

- **The shared expert** is in the experts of LWIE and in the mixer projections of Splash.
- **Alone means something else.** Splash's figures have a command for each dispatch, about 4 µs more for each outside the experts. LWIE's have one for each part, which can hold several dispatches. Neither sum is a cycle. They rank the parts. The table also has the sum of LWIE's parts under the pass as it runs, which shows what the cuts add.
- **The recurrent state** is written only in some passes, and a pass that runs again does not write it. That write is in the cycle and not in the stage.
- **Repack.** In [Splash's captured cycle](splash-profile.md#headroom) every routed expert was resident, and its repack ran with the jobs that the last host step had left. Splash's sum of the experts holds that repack, 2.94 ms with 8 rows and 3.46 with one, each dispatch alone. LWIE's parts convert nothing, so compare them with Splash's sum less the repack too. LWIE's own conversion is in the wait inside a pass.

## Figures

On 2026-12-24 at 08d10a2, macOS 27.2.1, 8,866 expert slots, swap level, a peak of 18.40 GB. The four prompts of issue #42, 1,024 tokens, launch sampling. **Splash's column is from [its own profile](splash-profile.md), another session.** One reply for each prompt and visit, so the rates vary with the text, and this is not a comparison of speed.

### The cycle

| Prompt | Cycle, median ms | Rows | Tokens per cycle | Missing experts | Without work, mean ms | Share of the cycle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `code` | 22.38 | 5.1 | 3.21 | 1.4 | 1.06 | 4.9% |
| `code-new` | 21.88 | 4.9 | 3.25 | 1.7 | 1.17 | 5.3% |
| `prose` | 20.18 | 4.1 | 2.10 | 0.4 | 0.87 | 4.3% |
| `prose-new` | 20.05 | 4.3 | 2.26 | 0.2 | 0.80 | 4.0% |

- **The device waits little.** 4.0% to 5.3% of a cycle, against 7% to 22% for Splash. No cycle was lost.
- **0.57 to 0.58 ms of it lie between commands** in every prompt: 0.18 to 0.19 ms until the host encodes, 0.18 for the news of a command's end, 0.10 to 0.11 for a command's start, 0.06 for the commit and 0.02 for the tree.
- **The rest, 0.22 to 0.60 ms, is the wait for experts inside a pass**, against 1.5 to 5.7 ms in Splash. A pass that missed nothing took up to 0.21 ms longer than its replay, so part of that figure is not a miss.
- **The profile does not disturb the reply.** The mean cycle with it differs by 0.01 to 0.47 ms from the one without, and two equal visits differ by up to 0.80 ms.
- **Checking all 16 rows loses.** The arm `w` gave 89 to 125 tokens/s in the four prompts, less than every visit of the usual arm on the same prompt.

### The stages

Medians in ms, each part alone, with every expert in memory.

| Stage | 1 row | 2 rows | 4 rows | 8 rows | 16 rows | Splash, 1 row | Splash, 8 rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense products and stream mixes | 6.70 | 7.36 | 8.76 | 9.01 | 10.20 | 7.14 | 7.91 |
| · Mixes | 2.39 | 2.55 | 2.96 | 3.07 | 3.70 | | |
| · Products of the recurrent blocks | 3.22 | 3.60 | 4.53 | 4.60 | 5.05 | | |
| · Products of the attention blocks | 1.10 | 1.21 | 1.27 | 1.35 | 1.45 | | |
| Experts | 3.74 | 5.07 | 7.16 | 10.04 | 14.82 | 15.27 | 19.95 |
| Recurrent step | 0.56 | 0.60 | 0.61 | 0.68 | 0.92 | 0.60 | 0.68 |
| Attention and its index | 0.22 | 0.24 | 0.33 | 0.33 | 0.36 | 0.32 | 0.37 |
| N-gram, embedding and row copies | 0.22 | 0.22 | 0.21 | 0.26 | 0.44 | 0.06 | 0.09 |
| Draft | 1.98 | 1.98 | 1.98 | 1.98 | 1.98 | | 1.77 |
| Head, selection and commit | 1.44 | 1.45 | 1.73 | 1.86 | 2.11 | 1.52 | 1.75 |
| **Pass as it runs** | 12.39 | 14.46 | 18.26 | 21.54 | 27.94 | | |
| Its parts together | 12.93 | 15.00 | 18.85 | 22.26 | 28.94 | | |
| Difference of two equal runs | +0.004 | -0.013 | +0.018 | +0.048 | +0.061 | | |

### What is left to gain

1. **The dense products and mixes with several rows.** The only stage that is clearly behind Splash: 1.10 ms at 8 rows, and 0.44 ms ahead at one. From one row to 8 it grows by 2.31 ms, and Splash's by 0.77. The largest step is in the products of the recurrent blocks, 0.93 ms from two rows to four.
2. **The experts by themselves.** They are far below Splash's sum, also without its repack of 2.94 ms at 8 rows and 3.46 at one, but they are the part that grows most: 3.42 of the 5.87 ms that a pass gains from one row to four.
3. **The gaps between commands**, at most 0.57 ms of a cycle. [Issue #123](https://github.com/ddonofrio/lwie/issues/123) works on them.
4. **Small parts.** The draft is 0.21 ms behind Splash's sum, the n-gram part 0.17 and the head 0.11 at 8 rows. Each is under the 0.24 ms that the rule below asks for, so none counts yet.

## Commands

Stop Splash and `lwied` first, and leave the machine idle. The prompts are those of [issue #42](https://github.com/ddonofrio/lwie/issues/42), as in [the loop's own runs](compute/DEVELOPMENT.md#generate-with-the-speculation-loop).

```sh
cargo run --release --locked --example speculate -- MODEL-00001-of-00002.gguf DRAFT sequences.txt 1024 --prompts 49,38,42,43 --stops 248044,248046 --arms 1x4,1x4p --visits 2 > launch.jsonl
cargo run --release --locked --example speculate -- MODEL-00001-of-00002.gguf DRAFT sequences.txt 1024 --prompts 49,38,42,43 --stops 248044,248046 --arms 1x4wp > rows.jsonl
python3 -B ../../../../scripts/cycle_profile.py launch.jsonl rows.jsonl
```

`p` behind an arm asks for the profile. `1x4` beside it, in the order ABBA, shows whether the notes cost speed. `w` checks every row that the tree has, up to 16, and its replays also run the first 1, 2, 4 and 8 rows of each pass, so that every size has the same texts. `--replays` sets how many cycles run again, 128 by default.

## Rules fixed before the run

- The first 64 cycles of a reply do not count, as with Splash.
- `1x4p` against `1x4` decides whether the first part disturbs the reply. If the median cycle differs by more than the range of equal arms, only the shares count.
- A replay that still misses an expert does not count.
- A difference between two stages or engines counts from five times the *difference of two equal runs*.
