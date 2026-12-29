# QWEN4-99 · Should a prompt leave the experts of its last tokens in the store?

**Status.** Rejected · **Stage.** Out of the code · **Scope.** First tokens of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro · **Opened.** 2026-12-28

## Reason

[Issue #271](https://github.com/ddonofrio/lwie/issues/271). Since [QWEN4-97](qwen4-97.md) the prompt pass gives the first token. It comes 9 to 17 ms sooner, but at 4,000 tokens the token after it takes 20 ms and not 12.7.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The pass runs absent experts from the memory they were read into. They take no slot |
| Mechanism | *Likely, not measured.* The plain step for the last token left its experts in the store, and the token after it uses many of them |
| The form | `Options::prime` with `Options::hand_over`: the pass converts the experts of the last rows into slots as it runs them |
| Its cost | Before each block of the last group the host waits for the routes. A group that reads its experts ahead does not wait otherwise |
| Prediction | Up to 7 ms less in the second token at 4,000 tokens, and 0 to 8 ms more in the first |
| Control | `0` keeps none, and `last-step` reads the last token by a step, in the same process |
| Falsifier | The step after the first token reads no more experts with `0` than with `last-step` |
| Acceptance | The first two tokens together take less, and the first one no more beyond the noise. If only some lengths win, only those |

## Evidence

On the Mac mini with M5 Pro, 2026-12-28, 20:53 to 21:05 UTC, tree `5edeba04`, `turn.sh prime`: eight processes, all accepted by `steady.py`, four texts in each. Medians in milliseconds, of 16 replies an arm at 4,000 tokens and of 8 elsewhere:

| Prompt | Arm | First token | The token after it | Both | Mean of tokens 3 to 65 |
| --- | --- | ---: | ---: | ---: | ---: |
| 4,000 | `last-step` | 1,318.9 | 12.5 | 1,331.4 | 12.09 |
| 4,000 | 0 | 1,301.6 | 20.0 | 1,321.6 | 12.09 |
| 4,000 | 1 | 1,305.6 | 21.3 | 1,327.0 | 12.10 |
| 4,000 | 16 | 1,305.7 | 20.7 | 1,326.5 | 12.10 |
| 4,000 | 64 | 1,306.0 | 20.5 | 1,326.9 | 12.10 |
| 1,000 | `last-step` | 372.3 | 12.0 | 384.2 | 11.63 |
| 1,000 | 0 | 360.2 | 13.9 | 374.0 | 11.68 |
| 1,000 | 1 | 362.1 | 13.9 | 375.8 | 11.65 |
| 1,000 | 16 | 362.2 | 13.8 | 375.8 | 11.64 |
| 1,000 | 64 | 361.9 | 13.5 | 375.6 | 11.65 |
| 24 after 4,000 | `last-step` | 78.9 | 12.5 | 91.4 | 12.08 |
| 24 after 4,000 | 0 | 67.6 | 14.7 | 82.2 | 12.09 |
| 24 after 4,000 | 1 | 67.4 | 14.6 | 81.9 | 12.09 |
| 24 after 4,000 | 16 | 66.7 | 14.4 | 81.1 | 12.09 |
| 24 after 4,000 | 64 | 64.7 | 14.3 | 79.0 | 12.09 |

- **The falsifier occurred.** No arm read an expert in any of the 64 steps, and the token after the first still took 7.5 ms more at 4,000 tokens.
- Keeping experts makes the first token 4 ms later at 4,000 tokens and 2 ms at 1,000, which is the wait for the routes. The 2.9 ms less with 64 tokens in a turn lie inside the 10 ms between texts.
- The store here had every expert of the text. So the run does not show what `prime` gives a reply whose experts are absent.
- Two first tokens of arm 0 at 1,000 tokens took 541 and 551 ms, for a cause not known. They stay in.
- [QWEN4-97](qwen4-97.md)'s gain in the first token holds: 17.3, 12.1 and 11.4 ms.

What the step after the prompt does have beside it is the thread that gives the store its memory back: [QWEN4-100](qwen4-100.md).

`an_answer_has_the_bits_of_the_last_row` reads prompts and turns with the experts of four tokens kept, and the bits stay.

## Afterwards

`Options::prime`, `Options::hand_over` and `plain_step prime` left the code on 2026-12-29. They cost 2 to 9 ms in the first token and shortened no step where the store has every expert. [An independent review](https://github.com/ddonofrio/lwie/issues/91#issuecomment-8190711768) asks for one more case before: a new process, whose store misses experts in the reply. There a count gave 5% to 22% fewer misses at 8,704 slots ([figures](../../benchmarks/results/qwen4-memory/README.md)). [The last commit that has them](https://github.com/ddonofrio/lwie/blob/95430c05/modules/apple-m5-pro/qwen4/compute/src/prompt/mod.rs).

## Next step

None here. [QWEN4-100](qwen4-100.md) takes the time of the memory. The runs are in `~/lwie-prime-results` on the Mac mini, from [turn.sh](https://github.com/ddonofrio/lwie/blob/95430c05/benchmarks/results/qwen4-prompt-rows/turn.sh).
