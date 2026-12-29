# QWEN4-97 · Can the prompt pass give the first token itself?

**Status.** Confirmed · **Stage.** On by default · **Scope.** First token of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompts and turns of two tokens or more. A turn of one is untimed · **Opened.** 2026-12-28

## Reason

[Issue #259](https://github.com/ddonofrio/lwie/issues/259). The pass reads all but the last token of a prompt, and a plain step reads the last one. That step is the first token less the time of the pass, which earlier runs have:

| Record | Tokens | The step, ms |
| --- | ---: | ---: |
| [attention-tiles-main.tsv](../../benchmarks/results/qwen4-prompt/attention-tiles-main.tsv) | 4,000 | 16.1 to 17.9 |
| The same | 32,000 | 17.4 to 20.6 |
| [QWEN4-95](qwen4-95.md), the accepted process | 4,000 | 19.1 to 22.4 |
| The same | 32,000 | 22.1 to 24.3 |

A plain step inside a reply takes 12 to 13 ms. The one after a prompt also reads the experts of the last token.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The step goes through 40 blocks for one row, with a wait for the host at each absent expert |
| Mechanism | One more row in the pass costs about 0.3 ms. Only the last block and the head are left, because the pass stops at the keys and values there |
| The form | `Options::answer`. After the last block has stored every row, the last row alone attends, routes, runs its experts, and goes to the head |
| Rejected on paper | The last block whole for the last group, as the ticket has it. That is about 1/40 of the time of four chunks, 60 ms and more, so it costs more than the step. *My arithmetic* |
| Prediction | 12 to 20 ms less to the first token at every length. Part of it can move to the first cycle of the reply, which then reads the experts that the step had read |
| Control | `last-step`, the same pass with the step, in the same process |
| Invariant | The last row has the bits that it has when the pass scores every row, which the fidelity gate by the prompt route reads |
| Falsifier | The first two tokens together take as long as before |

## Rounding

The row of the first token rounds as the other rows of the prompt do, and no longer as a plain step. Everything after it keeps its arithmetic. `an_answer_has_the_bits_of_the_last_row` compares the row with that of `score_prompt`, bit for bit, with the steps that follow. So the gate's result for the rows of the prompt pass covers it.

The kernels take the form of a prompt without its last token, as before, so a prompt of 512 tokens keeps the form of few.

## Where a step stays

- A text of one token in an empty session.
- An engine with `Settings::registers`, whose checks need the bits of plain steps.
- A set of forms without `mixes`, `mixonce` or `attention_tiles`. The streams of the last block then already have what the last row would add.

## Evidence

On the Mac mini with M5 Pro, 2026-12-28, tree `f7f62f15` (this change with the scan of [QWEN4-98](qwen4-98.md) beside it, off), `turn.sh answer`. Four processes a row in mirrored order, two visits an arm, all eight accepted by `steady.py`. Medians of eight visits, in milliseconds:

| Tokens | First token, step | First token, pass | Less | The token after it | Both tokens |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 181.8 to 191.2 | 175.5 to 202.9 | 10.6 | 0.3 more | 10.6 less |
| 256 | 287.2 to 290.0 | 276.7 to 280.7 | 9.4 | 0.2 more | 9.1 less |
| 1,000 | 358.5 to 361.2 | 347.1 to 349.1 | 11.8 | 1.8 more | 9.8 less |
| 4,000 | 1,313.8 to 1,319.2 | 1,296.4 to 1,300.0 | 17.4 | 7.5 more | 11.0 less |
| 24 after 4,000 | 194.3 to 198.8 | 181.4 to 188.6 | 14.2 | 2.8 more | 11.5 less |

The ranges are those of the processes' medians. One visit of the pass at 64 tokens took 230.8 ms, with every kernel twice as long as usual, and stays in.

- **It wins at every length**, by 9 to 17 ms, and by 9 to 11 ms over the first two tokens. The falsifier did not occur.
- **Part of the gain at 4,000 tokens moves to the next token**, as the prediction allows. The step after it takes 20 ms and not 12.7. The likely reason is that it reads the experts that the step had read. *Not measured.*
- The last block and the head take 1.6 to 1.9 ms in the pass.
- The footprint at 4,000 tokens is 18.74 GB, against 18.85.
- Both arms give the same first two tokens. Their margins differ by 0.005 to 0.54, because the row now rounds as in the pass.
- `an_answer_has_the_bits_of_the_last_row`, `an_answer_that_chooses_blocks_has_the_bits_of_the_last_row` and the tests of replies and conversations pass on the Mac. The gate was not run again: the row has the bits of `score_prompt`, whose rows passed it.

**Beside Splash.** The same tree with its default settings, by the method of [the series](../../benchmarks/results/qwen4-beside-splash/README.md): processes Splash, LWIE, LWIE, Splash, new texts, replies of 64 tokens, 6,614 slots in Splash, every visit accepted. Seconds to the first token, median and range:

| Tokens | Visits of each | LWIE | Splash | Less |
| ---: | ---: | ---: | ---: | ---: |
| 4,000 | 4 | 1.360 (1.349 to 1.424) | 1.490 (1.434 to 1.582) | 8.7% |
| 100,000 | 2 | 34.95 (34.91 to 34.99) | 37.23 (37.16 to 37.30) | 6.1% |

Both points were level in the series. At 4,000 tokens only 9 ms separate the ranges. The gain is of everything since the series, not of this change alone. The peak footprint was 19.24 GB in LWIE and 19.17 in Splash.

The raw times are in `~/lwie-rows-results-6` and `~/lwie-beside-1/run` on the Mac mini.

## History

- 2026-12-28 · Opened, written and tested in the emulator.
- 2026-12-28 · Confirmed on the Mac mini. On by default.

## Next step

The step after the first token at 4,000 tokens may still give up to 7 ms, if the pass leaves the experts of the last token in the store: [QWEN4-99](qwen4-99.md).

One new token after a held session takes the pass too. The tests compare its bits with those of `score_prompt`. Its time was not measured.
