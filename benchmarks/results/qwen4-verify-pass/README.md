# Passes of 1 to 16 rows of Qwen4-35B-A3B in LWIE

> **Speeds on this page are provisional.** [Why](../README.md#speed-is-being-measured-again)

Measured on 24 December 2026 for [issue #88](https://github.com/ddonofrio/lwie/issues/88), on the Mac mini with M5 Pro and 24 GiB. [The verify pass](../../../modules/apple-m5-pro/qwen4/verify-pass.md) reads a tree of guesses at once. [QWEN4-40](../../../.agents/investigations/qwen4-40.md) holds the investigation. The numbers come from commit `b8d6bac`, except where a section names another.

## Predictions

The four texts of [the fidelity protocol](../../qwen4-fidelity.md), 4,096 scored positions, half code and half prose. In a tree each pass has eight rows: three tokens of the text and five refused ones beside them. **Every size passes, and so do trees.**

| Rows of a pass | Splash, `run-4`: same top token / overlap of the odds | Code | Prose | The scalar reference |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 95.78% / 96.21% | 97.75% / 98.00% | 93.80% / 94.42% | 96.80% / 96.85% |
| 2 | 95.65% / 96.21% | 97.75% / 97.99% | 93.55% / 94.42% | 96.46% / 96.71% |
| 4 | 95.92% / 96.21% | 97.71% / 98.02% | 94.14% / 94.40% | 96.80% / 96.59% |
| 8 | 95.65% / 96.00% | 97.51% / 97.99% | 93.80% / 94.01% | 96.36% / 96.47% |
| 16 | 95.58% / 96.06% | 97.31% / 97.99% | 93.85% / 94.14% | 96.29% / 96.49% |
| 8, a tree | 95.61% / 96.14% | 97.75% / 97.98% | 93.46% / 94.29% | 96.95% / 96.69% |
| *The mark, 98% of Splash's agreement with itself* | 94.51% / 95.07% | | | |

The passes of 1 and 8 rows ran at `b8d6bac` and the others at `7a614541`. The scalar reference is LWIE's own, in f32 with the same int8 keys and values.

- **A token can change with the size of its pass.** Against passes of one row, the first choice differs in 3.3% of the positions at 2 rows, 3.6% at 4, 3.5% at 8, 3.4% at 16 and 2.9% in trees. That is about as much as between any of them and the scalar reference.
- **No size is clearly further from the model.** Against the scalar reference the sizes lie within 0.7 points of first choices and 0.4 of the odds. One standard error of such a count is about 0.3 points, so the lower values at 8 and 16 rows may be chance.
- **Two rows already differ as much as sixteen**, so the difference does not grow with the rows. What starts it is still open.
- **The head is not the cause.** In registers it changes one first choice of 4,096.
- **Prose alone is below the mark at every size**, as with [the plain step](../qwen4-plain-step/README.md#predictions).

### Which stage starts it

Not measured yet. [stages.sh](stages.sh) scores the same texts in passes of 1 and of 8 rows with one stage at a time in registers, where a stage has the same arithmetic at both sizes. `none` is the engine as it is. A stage in registers also takes the rows in BF16 out of the whole engine, so `f32`, which only does that, is the base of the stages. `all` has every stage in registers, so what differs there comes from the order of the recurrent sums.

**The rule, fixed before the run.** Intervals are 95% for the six stages together.

1. The rows in BF16 start a part of the difference if `f32` differs less than `none`, with the interval over zero.
2. A stage starts a part of it if its arm differs less than `f32`, with the interval over zero.
3. If no stage does, a second run leaves out one stage at a time, with the five others in registers: `ARMS="products,mixes,attention,ngram,head …"`. A stage starts a part of it if its return makes more choices differ than in `all`, with the interval under zero.
4. If that names none either, the answer is that no single stage starts it, and the issue closes with that.

[stages.py](stages.py) also writes every position of `none` whose first choice differs, with both scores.

## Time by rows

Milliseconds from the call to the result, medians of 64 passes, on a code text after 800 tokens. The sizes ran upward and then downward, and the two agree within 0.4 ms. A tree keeps three tokens of the text, and its other rows are likely tokens that the text does not have. Copies hold one token many times, so they need few experts. Splash's times are those of [its profile](../../../modules/apple-m5-pro/qwen4/splash-profile.md), not of a run beside this one.

| Rows | Tree, up / down | Experts per block | Copies, up / down | Splash, copies |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12.82 / 12.97 | 8.0 | 12.98 / 12.91 | 15.37 |
| 2 | 15.07 / 15.23 | 13.0 | 14.22 / 14.21 | 17.24 |
| 3 | 17.64 / 17.67 | 17.1 | 15.70 / 15.70 | |
| 4 | 19.18 / 19.05 | 20.0 | 16.35 / 16.33 | 18.45 |
| 6 | 21.35 / 21.21 | 25.1 | 17.19 / 17.20 | |
| 8 | 22.57 / 22.44 | 28.4 | 17.60 / 17.56 | 20.00 |
| 9 | 24.98 / 24.82 | 30.2 | 20.06 / 20.07 | |
| 12 | 26.82 / 26.62 | 34.2 | 21.32 / 21.31 | |
| 16 | 28.96 / 28.93 | 38.2 | 22.06 / 22.08 | 23.84 |

- **Copies take 1.8 to 3.0 ms less than Splash's** at the five sizes that it recorded.
- **A tree of 8 rows misses the goal of the investigation**, 21.3 ms. That is Splash's 8-row cycle without host steps, less its draft.
- **The line of the trees is 14.39 + 1.01 ms for each row**, but no line fits well: the times are up to 2.5 ms from it. The third row costs about 2.5 ms and the ninth 2.4, and rows 5 to 8 cost 0.6 to 1.3 each. So the loop takes the time of each size and not a line.
- **The commit of the kept rows adds 0.19 to 0.21 ms** at every size, in a command of its own after the pass. Splash's cycle has that work inside. The loop can put it into the command of the draft, which saves that command.
- **A second run at `7a614541`**, which has the final attention and mixes, takes 0.1 to 0.4 ms less: trees 12.7, 14.9, 17.4, 18.9, 22.3 and 28.6 ms at 1, 2, 3, 4, 8 and 16 rows. The third and the ninth row still cost most.

[rows.tsv](rows.tsv) has every size, and [commit.tsv](commit.tsv) the second run with the commit.

## Where the time goes

Trees, each part in commands of its own at `fc37c4b1`, means of two rounds in milliseconds. The parts add up to a little more than a pass.

| Part | 1 row | 2 rows | 3 rows | 4 rows | 8 rows | 9 rows | 12 rows | 16 rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Experts, with their router | 3.74 | 5.24 | 6.64 | 7.43 | 10.42 | 11.62 | 13.27 | 15.03 |
| Products around the recurrent step and the attention | 4.34 | 4.87 | 5.43 | 5.91 | 6.08 | 6.43 | 6.53 | 6.68 |
| Mixes of the streams | 2.43 | 2.55 | 2.90 | 2.95 | 3.12 | 3.45 | 3.55 | 3.69 |
| Head and selection | 1.45 | 1.46 | 1.70 | 1.72 | 1.87 | 2.00 | 2.04 | 2.13 |
| Recurrent step | 0.64 | 0.66 | 0.72 | 0.78 | 0.86 | 0.93 | 0.99 | 1.10 |
| Attention | 0.27 | 0.35 | 0.35 | 0.35 | 0.36 | 0.41 | 0.42 | 0.44 |
| N-gram stage and embedding | 0.22 | 0.22 | 0.21 | 0.22 | 0.25 | 0.39 | 0.41 | 0.45 |

- **The experts are 6.7 of the 9.9 ms** that a tree grows by from 1 to 8 rows.
- **Half of the jump at the ninth row is outside the experts**, 1.1 ms in trees and in copies. The step from 9 to 12 rows costs those parts only 0.3 ms. Most of these kernels are compiled for 8 rows and then for 16, which fits, but no run has tried another size yet. The other half is in the experts, whose tiles hold 8 rows, so an expert with more rows is read twice.
- **The jump at the third row is 1.4 ms of experts** and 1.2 of the rest, where the dense products change to the matrix units.

[parts.tsv](parts.tsv) has every size, the copies, and the passes that were lost in the first round while the store still read experts.

## Forms of a pass

Trees, each form in two rounds of mirrored order. `total` in milliseconds, both rounds. The first arm of a size also reads the experts that are missing, so `again` is the arm to compare with.

| Form | 1 row | 2 rows | 4 rows | 8 rows | 16 rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| One command, `again` | 12.92 / 12.94 | 15.25 / 15.23 | 19.12 / 19.14 | 22.45 / 22.53 | 28.92 / 28.76 |
| **Block 0 starts early** | 12.74 / 12.72 | 15.03 / 14.99 | 18.89 / 18.92 | 22.30 / 22.20 | 28.83 / 28.51 |
| The same, then commands of 8 blocks | 12.75 / 12.69 | 14.93 / 14.97 | 18.99 / 18.87 | 22.32 / 22.18 | 28.75 / 28.49 |
| The same, then commands of 1 block | 12.74 / 12.79 | 15.06 / 15.08 | 18.88 / 18.90 | 22.37 / 22.32 | 28.71 / 28.67 |
| One command, state written in every pass | 13.22 / 13.23 | 15.40 / 15.38 | 19.23 / 19.20 | 22.75 / 22.60 | 28.98 / 28.79 |
| One command, 8 kept rows may wait | 12.95 / 12.94 | 15.27 / 15.22 | 19.06 / 19.07 | 22.57 / 22.56 | 28.95 / 28.81 |
| The host serves each block | 25.60 / 29.35 | 35.87 / 26.99 | 31.60 / 32.20 | 39.97 / 36.37 | 39.90 / 38.96 |

- **The early start is the default at every size.** It takes 0.09 to 0.33 ms less than one command in all ten pairs.
- **Smaller commands after it gain nothing.** The host has encoded the pass in about 0.28 ms, long before the device needs it.
- **Four kept rows may wait for the recurrent state**, and more than that gains nothing. Writing it in every pass costs about 0.3 ms at one row, 0.15 at two and 0.1 to 0.3 at 8.

## Memory

The store held 8,866 experts. The process reached at most 17.96 GB, below the ceiling of 20.03 GB, and swap did not grow in any run.
