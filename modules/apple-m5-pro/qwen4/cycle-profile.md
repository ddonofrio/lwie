# Where a cycle of LWIE spends its time

[Back to the module](README.md) · Journal entry [QWEN4-56](../../../.agents/investigations/qwen4-56.md) · [Issue #128](https://github.com/ddonofrio/lwie/issues/128)

This profile takes a decode cycle of LWIE apart as [the profile of Splash](splash-profile.md) does with the reference engine. **No device has run it yet**, so it has no figures.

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

## Commands

Stop Splash and `lwied` first, and leave the machine idle. The prompts are those of [issue #42](https://github.com/ddonofrio/lwie/issues/42), as in [the loop's own runs](compute/DEVELOPMENT.md#generate-with-the-speculation-loop).

```sh
cargo run --release --locked --example speculate -- MODEL-00001-of-00002.gguf DRAFT prompts.txt 1024 --arms 1x4,1x4p --visits 2 > launch.jsonl
cargo run --release --locked --example speculate -- MODEL-00001-of-00002.gguf DRAFT prompts.txt 1024 --arms 1x4wp > rows.jsonl
python3 -B ../../../../scripts/cycle_profile.py launch.jsonl rows.jsonl
```

`p` behind an arm asks for the profile. `1x4` beside it, in the order ABBA, shows whether the notes cost speed. `w` checks every row that the tree has, up to 16, and its replays also run the first 1, 2, 4 and 8 rows of each pass, so that every size has the same texts. `--replays` sets how many cycles run again, 128 by default.

## Rules fixed before the run

- The first 64 cycles of a reply do not count, as with Splash.
- `1x4p` against `1x4` decides whether the first part disturbs the reply. If the median cycle differs by more than the range of equal arms, only the shares count.
- A replay that still misses an expert does not count.
- A difference between two stages or engines counts from five times the *difference of two equal runs*.
