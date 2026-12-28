# QWEN4-97 · Can the prompt pass give the first token itself?

**Status.** Open · **Stage.** Written, on in the branch, not timed · **Scope.** First token of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompts and turns of two tokens or more · **Opened.** 2026-12-28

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

- A text of one token.
- An engine with `Settings::registers`, whose checks need the bits of plain steps.
- A set of forms without `mixes`, `mixonce` or `attention_tiles`. The streams of the last block then already have what the last row would add.

## Next step

`benchmarks/results/qwen4-prompt-rows/turn.sh answer-tests`, then `answer`, on the Mac mini, and the gate by the prompt route.
